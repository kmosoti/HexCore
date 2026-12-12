#![forbid(unsafe_code)]

//! Cordis-style Tripartite Capability Seams (`#15`).
//!
//! Unifies fallible external adapters and infallible in-memory projections under
//! Rust `1.100.1`'s universal Never type (`!`), supports spatial registry lookup via
//! supertrait upcasting, and binds dynamic registrations to `core::mem::DropGuard`
//! handles for deterministic LIFO unwinding.
//!
//! # Static vs. Dynamic Dispatch Boundary
//!
//! `CapabilitySeam<Req, Err = !>` eliminates error branches strictly under static
//! monomorphization (`fn call<S: CapabilitySeam<Req, Err = !>>(seam: &mut S, req: Req)`).
//! By contrast, [`SeamDirectory`] stores heterogeneous entries as `Arc<dyn ServiceBase>`
//! (`Send + Sync + Any`), so retrieving a typed interface at runtime requires calling
//! [`SeamDirectory::get_typed`] (or [`as_any`]) with knowledge of the concrete type.
//! Do not attempt to box heterogeneous `dyn CapabilitySeam` trait objects across distinct
//! `Ok`/`Err` associated types.

use std::any::{Any, TypeId};
use std::collections::BTreeMap;
use std::mem::DropGuard;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, RwLock};

/// Unified seam contract across fallible adapters (`Err = DomainError`)
/// and infallible projections (`Err = !`).
pub trait CapabilitySeam<Req> {
    type Ok;
    type Err;

    /// Executes the capability for `req`.
    fn invoke(&mut self, req: Req) -> Result<Self::Ok, Self::Err>;
}

/// Diverging control seam (for example, emergency kill-switch or parked exit)
/// where normal return is uninhabited.
pub trait DivergingSeam<Req> {
    type Err;

    /// Transitions into a diverging state or returns a boundary error.
    fn diverge(&mut self, req: Req) -> Result<!, Self::Err>;
}

/// Base lifecycle interface stored inside [`SeamDirectory`].
///
/// Supertrait upcasting (`&dyn SpecificSeam -> &dyn ServiceBase -> &dyn Any`)
/// avoids manual `as_any` shim boilerplate on every provider.
pub trait ServiceBase: Any + Send + Sync {
    /// Stable logical identifier for spatial registry lookup.
    fn service_id(&self) -> &'static str;

    /// Optional compact digest exposed to Zone 1 prompt projections.
    fn schema_digest(&self) -> Option<&str> {
        None
    }
}

/// Model-facing consumer seam linking a registered provider to a tool namespace.
pub trait ModelConsumerSeam: ServiceBase {
    /// Model-visible tool name.
    fn tool_name(&self) -> &'static str;

    /// Logical MCP or capability namespace.
    fn namespace(&self) -> &'static str;
}

/// Disjoint UI extension seam allowing workspace, stage-tab, timeline, or inspector
/// facets to mount into [`SeamDirectory`] without coupling `hexcore-runtime` to UI crates.
pub trait UiViewSeam: ServiceBase {
    /// Target UI mount region (`"nav"`, `"stage_tab"`, `"timeline"`, or `"inspector"`).
    fn mount_region(&self) -> &'static str;

    /// Human-readable title displayed on tabs, rails, or inspector headers.
    fn display_title(&self) -> &'static str;
}

/// Upcasts a specialized model-facing seam into a base service handle.
#[must_use]
pub fn as_service_base(seam: &dyn ModelConsumerSeam) -> &dyn ServiceBase {
    seam
}

/// Upcasts a specialized UI view seam into a base service handle.
#[must_use]
pub fn ui_seam_as_service_base(seam: &dyn UiViewSeam) -> &dyn ServiceBase {
    seam
}

/// Upcasts a base service handle into `&dyn Any` for typed downcasting.
#[must_use]
pub fn as_any(seam: &dyn ServiceBase) -> &dyn Any {
    seam
}

/// Opaque monotonic registration identifier assigned by [`SeamDirectory`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct RegistrationId(pub u64);

/// Errors emitted by [`SeamDirectory`] operations.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SeamError {
    /// A service with the same `service_id` or `TypeId` is already mounted.
    DuplicateService(&'static str),
    /// Internal registry lock was poisoned by a panicking thread.
    RegistryPoisoned,
}

/// Reversible effect handle binding a dynamic capability mount to `DropGuard`.
///
/// Dropping `SeamHandle` invokes its unmount closure deterministically;
/// calling [`SeamHandle::commit`] disarms rollback via [`DropGuard::dismiss`].
pub struct SeamHandle<F: FnOnce(RegistrationId)> {
    guard: DropGuard<RegistrationId, F>,
}

impl<F: FnOnce(RegistrationId)> SeamHandle<F> {
    /// Wraps a `RegistrationId` and its deterministic unmount closure.
    #[must_use]
    pub fn new(id: RegistrationId, unmount: F) -> Self {
        Self {
            guard: DropGuard::new(id, unmount),
        }
    }

    /// Returns the underlying registration identifier.
    #[must_use]
    pub fn id(&self) -> RegistrationId {
        *self.guard
    }

    /// Commits the registration permanently, disarming automatic unmount.
    pub fn commit(self) -> RegistrationId {
        DropGuard::dismiss(self.guard)
    }
}

struct RegisteredEntry {
    id: RegistrationId,
    service: Arc<dyn ServiceBase>,
}

#[derive(Default)]
struct SeamDirectoryInner {
    by_id: BTreeMap<&'static str, RegisteredEntry>,
    by_type: BTreeMap<TypeId, &'static str>,
}

/// Spatial capability directory supporting `TypeId` and `service_id` lookups
/// with reversible `DropGuard`-backed registration handles.
///
/// Time complexity: `O(log S)` per lookup/mount/unmount over `S` mounted services.
/// Space complexity: `O(S)` directory entries plus `O(1)` per `SeamHandle`.
#[derive(Clone, Default)]
pub struct SeamDirectory {
    next_id: Arc<AtomicU64>,
    inner: Arc<RwLock<SeamDirectoryInner>>,
}

impl SeamDirectory {
    /// Creates an empty [`SeamDirectory`].
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Mounts a concrete [`ServiceBase`] provider and returns a reversible [`SeamHandle`].
    ///
    /// Dropping the returned handle automatically removes the entry unless
    /// [`SeamHandle::commit`] is called.
    pub fn mount<S: ServiceBase>(
        &self,
        service: S,
    ) -> Result<SeamHandle<impl FnOnce(RegistrationId) + Send + Sync + 'static>, SeamError> {
        let service_id = service.service_id();
        let type_id = TypeId::of::<S>();
        let reg_id = RegistrationId(self.next_id.fetch_add(1, Ordering::Relaxed) + 1);
        let arc_service: Arc<dyn ServiceBase> = Arc::new(service);

        {
            let mut guard = self
                .inner
                .write()
                .map_err(|_| SeamError::RegistryPoisoned)?;
            if guard.by_id.contains_key(service_id) || guard.by_type.contains_key(&type_id) {
                return Err(SeamError::DuplicateService(service_id));
            }
            guard.by_id.insert(
                service_id,
                RegisteredEntry {
                    id: reg_id,
                    service: arc_service,
                },
            );
            guard.by_type.insert(type_id, service_id);
        }

        let inner = Arc::clone(&self.inner);
        Ok(SeamHandle::new(reg_id, move |expected_id| {
            if let Ok(mut guard) = inner.write()
                && guard
                    .by_id
                    .get(service_id)
                    .is_some_and(|e| e.id == expected_id)
            {
                guard.by_id.remove(service_id);
                guard.by_type.remove(&type_id);
            }
        }))
    }

    /// Looks up a mounted service by its logical `service_id`.
    #[must_use]
    pub fn get_by_id(&self, service_id: &str) -> Option<Arc<dyn ServiceBase>> {
        let guard = self.inner.read().ok()?;
        guard.by_id.get(service_id).map(|e| Arc::clone(&e.service))
    }

    /// Looks up a mounted service by concrete provider type `S` via `&dyn Any` downcast.
    #[must_use]
    pub fn get_typed<S: ServiceBase>(&self) -> Option<Arc<S>> {
        let guard = self.inner.read().ok()?;
        let service_id = guard.by_type.get(&TypeId::of::<S>())?;
        let entry = guard.by_id.get(service_id)?;
        let cloned: Arc<dyn ServiceBase> = Arc::clone(&entry.service);
        let any_arc: Arc<dyn Any + Send + Sync> = cloned;
        any_arc.downcast::<S>().ok()
    }

    /// Lists all mounted logical `service_id` keys in deterministic `BTreeMap` order (`O(S)`).
    #[must_use]
    pub fn service_ids(&self) -> Vec<&'static str> {
        self.inner
            .read()
            .map(|g| g.by_id.keys().copied().collect())
            .unwrap_or_default()
    }

    /// Returns the number of currently mounted services.
    #[must_use]
    pub fn len(&self) -> usize {
        self.inner.read().map(|g| g.by_id.len()).unwrap_or(0)
    }

    /// Returns `true` when no services are mounted.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;

    struct InfallibleEcho;
    impl CapabilitySeam<u32> for InfallibleEcho {
        type Ok = u32;
        type Err = !;

        fn invoke(&mut self, req: u32) -> Result<u32, !> {
            Ok(req * 2)
        }
    }

    struct FallibleCheck;
    impl CapabilitySeam<u32> for FallibleCheck {
        type Ok = u32;
        type Err = &'static str;

        fn invoke(&mut self, req: u32) -> Result<u32, &'static str> {
            if req == 0 {
                Err("zero rejected")
            } else {
                Ok(req)
            }
        }
    }

    struct SampleTool {
        id: &'static str,
    }

    impl ServiceBase for SampleTool {
        fn service_id(&self) -> &'static str {
            self.id
        }

        fn schema_digest(&self) -> Option<&str> {
            Some("sample:v1")
        }
    }

    impl ModelConsumerSeam for SampleTool {
        fn tool_name(&self) -> &'static str {
            "sample_tool"
        }

        fn namespace(&self) -> &'static str {
            "core"
        }
    }

    struct SampleUiPanel;

    impl ServiceBase for SampleUiPanel {
        fn service_id(&self) -> &'static str {
            "ui.inspector.metrics"
        }
    }

    impl UiViewSeam for SampleUiPanel {
        fn mount_region(&self) -> &'static str {
            "inspector"
        }

        fn display_title(&self) -> &'static str {
            "Metrics"
        }
    }

    #[test]
    fn infallible_and_fallible_seams_unify_via_never() {
        let mut echo = InfallibleEcho;
        let Ok(val) = echo.invoke(21);
        assert_eq!(val, 42);

        let mut check = FallibleCheck;
        assert_eq!(check.invoke(0), Err("zero rejected"));
        assert_eq!(check.invoke(7), Ok(7));
    }

    #[test]
    fn supertrait_upcast_and_directory_lookup_work() {
        let dir = SeamDirectory::new();
        let handle = dir.mount(SampleTool { id: "tool.sample" }).unwrap();
        let ui_handle = dir.mount(SampleUiPanel).unwrap();

        assert_eq!(
            dir.service_ids(),
            vec!["tool.sample", "ui.inspector.metrics"]
        );

        let base = dir.get_by_id("tool.sample").unwrap();
        assert_eq!(base.schema_digest(), Some("sample:v1"));

        let typed = dir.get_typed::<SampleTool>().unwrap();
        let up_base = as_service_base(&*typed);
        assert_eq!(up_base.service_id(), "tool.sample");
        assert!(as_any(up_base).downcast_ref::<SampleTool>().is_some());

        let ui_typed = dir.get_typed::<SampleUiPanel>().unwrap();
        assert_eq!(ui_typed.mount_region(), "inspector");
        assert_eq!(
            ui_seam_as_service_base(&*ui_typed).service_id(),
            "ui.inspector.metrics"
        );

        drop(ui_handle);
        drop(handle);
        assert!(dir.is_empty());
    }

    #[test]
    fn seam_handles_unwind_in_strict_lifo_order_and_commit_persists() {
        let log = Arc::new(Mutex::new(Vec::new()));
        {
            let l1 = Arc::clone(&log);
            let _h1 = SeamHandle::new(RegistrationId(1), move |id| l1.lock().unwrap().push(id.0));
            let l2 = Arc::clone(&log);
            let _h2 = SeamHandle::new(RegistrationId(2), move |id| l2.lock().unwrap().push(id.0));
            let l3 = Arc::clone(&log);
            let _h3 = SeamHandle::new(RegistrationId(3), move |id| l3.lock().unwrap().push(id.0));
        }
        assert_eq!(*log.lock().unwrap(), vec![3, 2, 1]);

        let dir = SeamDirectory::new();
        let committed = dir
            .mount(SampleTool {
                id: "tool.persistent",
            })
            .unwrap();
        let _id = committed.commit();
        assert_eq!(dir.len(), 1);
        assert!(matches!(
            dir.mount(SampleTool {
                id: "tool.persistent"
            }),
            Err(SeamError::DuplicateService("tool.persistent"))
        ));
    }
}
