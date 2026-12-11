use crate::diagnostic::internal::DiagnosticsRecorder;
use crate::render_phase::TrackedRenderPass;
use crate::render_resource::{CommandEncoder, RenderPassDescriptor};
use crate::renderer::{wgpu_wrapper, RenderDevice};
use alloc::borrow::Cow;
use bevy_derive::{Deref, DerefMut};
use bevy_ecs::change_detection::Tick;
use bevy_ecs::component::ComponentId;
use bevy_ecs::prelude::*;
use bevy_ecs::query::{QueryData, QueryFilter, QueryState};
use bevy_ecs::system::{
    Deferred, SystemAccess, SystemBuffer, SystemMeta, SystemName, SystemParam,
    SystemParamValidationError,
};
use bevy_ecs::world::unsafe_world_cell::UnsafeWorldCell;
use bevy_ecs::world::DeferredWorld;
#[cfg(feature = "trace")]
use bevy_log::info_span;
#[cfg(not(target_arch = "wasm32"))]
use bevy_tasks::ComputeTaskPool;
use core::marker::PhantomData;
use std::sync::{Mutex, MutexGuard, PoisonError};
use wgpu::CommandBuffer;

struct PendingCommandBuffersInner {
    /// Command buffers and closed encoders, in submission order.
    commands: Vec<PendingCommandBuffer>,
    /// The encoder render systems record into, shared between them until it is closed off into
    /// `commands`. It may be out with a system (`shared_out`).
    shared: Option<NamedEncoder>,
    /// Whether a running system holds the shared encoder.
    shared_out: bool,
    /// What systems that ran alongside the shared encoder's holder recorded or added, to follow the
    /// shared encoder once its holder gives it back.
    parked: Vec<PendingCommandBuffer>,
}

impl Default for PendingCommandBuffersInner {
    fn default() -> Self {
        Self {
            commands: Vec::new(),
            shared: None,
            shared_out: false,
            parked: Vec::new(),
        }
    }
}

struct NamedEncoder {
    encoder: CommandEncoder,
    /// How many times systems have asked for the encoder, about the passes it holds.
    uses: u32,
    #[cfg(feature = "trace")]
    name: Cow<'static, str>,
}

impl NamedEncoder {
    fn new(render_device: &RenderDevice, label: &str) -> Self {
        Self {
            encoder: render_device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some(label) }),
            uses: 0,
            #[cfg(feature = "trace")]
            name: Cow::Owned(label.into()),
        }
    }

    fn encoder(&mut self) -> &mut CommandEncoder {
        self.uses += 1;
        &mut self.encoder
    }

    fn into_pending(self) -> PendingCommandBuffer {
        PendingCommandBuffer::Encoder {
            encoder: self.encoder,
            #[cfg(feature = "trace")]
            name: self.name,
        }
    }
}

enum PendingCommandBuffer {
    Buffer(CommandBuffer),
    Encoder {
        encoder: CommandEncoder,
        #[cfg(feature = "trace")]
        name: Cow<'static, str>,
    },
}

impl PendingCommandBuffersInner {
    /// Closes the shared encoder off into `commands`.
    fn flush_shared(&mut self) {
        debug_assert!(!self.shared_out, "the shared command encoder is out");
        if let Some(shared) = self.shared.take() {
            self.commands.push(shared.into_pending());
        }
    }

    /// Adds a command after everything recorded so far by the systems that ran before the caller.
    fn append(&mut self, command: PendingCommandBuffer) {
        if self.shared_out {
            // The holder runs alongside the caller, so either order is right; the command follows
            // the shared encoder, which holds what ran before both.
            self.parked.push(command);
        } else {
            self.flush_shared();
            self.commands.push(command);
        }
    }

    /// The shared encoder to a system, or an encoder of its own if another system holds it.
    fn acquire(&mut self, render_device: &RenderDevice, label: &str) -> HeldEncoder {
        if self.shared_out {
            HeldEncoder::Own(NamedEncoder::new(render_device, label))
        } else {
            // The encoder first, so that a failure to create one leaves the slot free.
            let shared = self
                .shared
                .take()
                .unwrap_or_else(|| NamedEncoder::new(render_device, label));
            self.shared_out = true;
            HeldEncoder::Shared(shared)
        }
    }

    /// A system's encoder given back when it ends.
    fn release(&mut self, held: HeldEncoder) {
        match held {
            HeldEncoder::Shared(encoder) => {
                let full = encoder.uses >= USES_PER_COMMAND_BUFFER;
                self.shared = Some(encoder);
                self.shared_out = false;
                if full || !self.parked.is_empty() {
                    self.flush_shared();
                    self.commands.append(&mut self.parked);
                }
            }
            HeldEncoder::Own(encoder) => self.append(encoder.into_pending()),
        }
    }
}

/// How many uses of the shared encoder (about one per pass) close it off into a command buffer when
/// the system using it ends. Each command buffer costs wgpu a fixed amount to finish and submit,
/// while what its passes cost to finish grows with them, and command buffers finish in parallel:
/// a few of about equal size finish soonest. Measured in TS3R's live town view against 2 (more
/// command buffers) and 8 (longer finishing), 4 finished and submitted soonest.
const USES_PER_COMMAND_BUFFER: u32 = 4;

enum HeldEncoder {
    Shared(NamedEncoder),
    Own(NamedEncoder),
}

impl HeldEncoder {
    fn encoder(&mut self) -> &mut CommandEncoder {
        match self {
            HeldEncoder::Shared(named) | HeldEncoder::Own(named) => named.encoder(),
        }
    }
}

wgpu_wrapper!(struct WgpuPendingCommandBuffersInner(PendingCommandBuffersInner));

/// A resource that holds command buffers and encoders that are pending submission to the render queue.
///
/// Render systems record through [`RenderContext`] into one command encoder that they share, in
/// the order they run, rather than into one each: wgpu's costs per command buffer (its resource
/// trackers are sized to every buffer and texture on the device, and at submission each command
/// buffer gets a barrier command buffer of its own) are then paid per group of systems. The
/// shared encoder is closed off into a command buffer of its own by
/// [`PendingCommandBuffers::flush_encoder`] (the camera driver does so around each camera, so
/// that cameras finish in parallel), or when a finished command buffer or another encoder is
/// added after it. A system that runs while another holds the shared encoder records into an
/// encoder of its own, which follows the shared one.
#[derive(Resource)]
pub struct PendingCommandBuffers(Mutex<WgpuPendingCommandBuffersInner>);

impl Default for PendingCommandBuffers {
    fn default() -> Self {
        Self(Mutex::new(WgpuPendingCommandBuffersInner::new(
            PendingCommandBuffersInner::default(),
        )))
    }
}

impl PendingCommandBuffers {
    fn inner(&mut self) -> &mut PendingCommandBuffersInner {
        self.0.get_mut().unwrap_or_else(PoisonError::into_inner)
    }

    fn lock(&self) -> MutexGuard<'_, WgpuPendingCommandBuffersInner> {
        self.0.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Adds finished command buffers after everything recorded so far.
    pub fn push(&mut self, buffers: impl IntoIterator<Item = CommandBuffer>) {
        let inner = self.inner();
        for buffer in buffers {
            inner.append(PendingCommandBuffer::Buffer(buffer));
        }
    }

    /// Adds an unfinished encoder after everything recorded so far; it is finished just before
    /// submission.
    pub fn push_encoder(&mut self, encoder: CommandEncoder, name: impl Into<Cow<'static, str>>) {
        #[cfg(not(feature = "trace"))]
        let _ = name;

        self.inner().append(PendingCommandBuffer::Encoder {
            encoder,
            #[cfg(feature = "trace")]
            name: name.into(),
        });
    }

    /// The shared encoder, opened with this label if there is none, to record into after
    /// everything recorded so far.
    pub fn command_encoder(
        &mut self,
        render_device: &RenderDevice,
        label: &str,
    ) -> &mut CommandEncoder {
        let inner = self.inner();
        debug_assert!(!inner.shared_out, "the shared command encoder is out");
        inner
            .shared
            .get_or_insert_with(|| NamedEncoder::new(render_device, label))
            .encoder()
    }

    /// Closes the shared encoder, so that what is recorded next goes into a command buffer of its
    /// own. The closed encoders are finished in parallel just before submission, so a flush
    /// between large groups of work (such as between cameras) lets them finish at once.
    pub fn flush_encoder(&mut self) {
        self.inner().flush_shared();
    }

    pub fn finish(&mut self) -> impl Iterator<Item = CommandBuffer> {
        #[cfg(feature = "trace")]
        let _finish_command_buffers_span = info_span!("finish_command_buffers").entered();

        let inner = self.inner();
        inner.flush_shared();
        let commands = core::mem::take(&mut inner.commands).into_iter();

        #[cfg(target_arch = "wasm32")]
        {
            finish_sequential(commands)
        }

        #[cfg(not(target_arch = "wasm32"))]
        {
            finish_parallel(commands)
        }
    }

    pub fn is_empty(&self) -> bool {
        let inner = self.lock();
        inner.commands.is_empty()
            && inner.shared.is_none()
            && !inner.shared_out
            && inner.parked.is_empty()
    }

    /// The number of command buffers that would be submitted now.
    pub fn len(&self) -> usize {
        let inner = self.lock();
        // The shared encoder counts whether it is here or out with a system.
        inner.commands.len()
            + usize::from(inner.shared.is_some() || inner.shared_out)
            + inner.parked.len()
    }
}

/// Finishes pending command buffers sequentially, preserving their order.
///
/// Used on wasm, where wgpu command encoders and buffers are `!Send` and so
/// cannot be finished across task pool threads.
#[cfg(target_arch = "wasm32")]
fn finish_sequential(
    commands: impl Iterator<Item = PendingCommandBuffer>,
) -> impl Iterator<Item = CommandBuffer> {
    commands.into_iter().map(|command| match command {
        PendingCommandBuffer::Buffer(command_buffer) => command_buffer,
        PendingCommandBuffer::Encoder { encoder, .. } => encoder.finish(),
    })
}

/// Finishes pending command encoders in parallel on the [`ComputeTaskPool`],
/// then reassembles the command buffers in their original order.
#[cfg(not(target_arch = "wasm32"))]
fn finish_parallel(
    commands: impl Iterator<Item = PendingCommandBuffer>,
) -> impl Iterator<Item = CommandBuffer> {
    let mut command_buffers = Vec::with_capacity(commands.size_hint().0);
    let mut finished_encoders = ComputeTaskPool::get().scope(|scope| {
        for (index, command) in commands.into_iter().enumerate() {
            match command {
                PendingCommandBuffer::Buffer(command_buffer) => {
                    command_buffers.push((index, command_buffer));
                }
                PendingCommandBuffer::Encoder {
                    encoder,
                    #[cfg(feature = "trace")]
                    name,
                } => {
                    scope.spawn(async move {
                        #[cfg(feature = "trace")]
                        let _span =
                            info_span!("finish_command_buffer", system = name.as_ref()).entered();
                        (index, encoder.finish())
                    });
                }
            }
        }
    });

    command_buffers.append(&mut finished_encoders);
    command_buffers.sort_unstable_by_key(|(index, _)| *index);
    command_buffers
        .into_iter()
        .map(|(_, command_buffer)| command_buffer)
}

wgpu_wrapper!(struct WgpuHeldEncoder(Option<HeldEncoder>));

/// The encoder a running system records into, if it has recorded yet (see [`RenderContext`]).
pub struct RenderContextState(WgpuHeldEncoder);

impl Default for RenderContextState {
    fn default() -> Self {
        Self(WgpuHeldEncoder::new(None))
    }
}

/// Marks a system that takes a [`RenderContext`] as having deferred effects, as it did when every
/// system's encoder was handed over after it ran, so that the scheduler keeps every ordering
/// requested between render systems, weak ones (`chain_weak`) included: the order in which they
/// run is the order in which their commands reach the GPU.
#[derive(Default)]
pub struct RenderContextOrder;

impl SystemBuffer for RenderContextOrder {
    fn queue(&mut self, _system_meta: &SystemMeta, _world: DeferredWorld) {}
}

/// A system parameter that provides access to a command encoder and render device for issuing
/// rendering commands inside any system running beneath the root [`super::RenderGraph`] schedule in the
/// [`super::render_system`] system.
///
/// A system's first use of the encoder takes the one [`PendingCommandBuffers`] shares between
/// render systems, and gives it back when the system ends, so that what systems record goes into
/// as few command buffers as their order allows.
#[derive(SystemParam)]
pub struct RenderContext<'w, 's> {
    pending: Res<'w, PendingCommandBuffers>,
    held: Local<'s, RenderContextState>,
    _order: Deferred<'s, RenderContextOrder>,
    system_name: SystemName,
    render_device: Res<'w, RenderDevice>,
    diagnostics_recorder: Option<Res<'w, DiagnosticsRecorder>>,
}

impl<'w, 's> RenderContext<'w, 's> {
    /// Returns the render device associated with this render context.
    pub fn render_device(&self) -> &RenderDevice {
        &self.render_device
    }

    /// Returns the diagnostics recorder, if available.
    pub fn diagnostic_recorder(&self) -> Option<Res<'w, DiagnosticsRecorder>> {
        self.diagnostics_recorder.as_ref().map(Res::clone)
    }

    /// Returns the current command encoder, creating one if it does not already exist.
    pub fn command_encoder(&mut self) -> &mut CommandEncoder {
        let held = &mut self.held.0 .0;
        held.get_or_insert_with(|| {
            self.pending
                .lock()
                .acquire(&self.render_device, self.system_name.as_str())
        })
        .encoder()
    }

    /// Begins a tracked render pass with the given descriptor.
    pub fn begin_tracked_render_pass<'a>(
        &'a mut self,
        descriptor: RenderPassDescriptor<'_>,
    ) -> TrackedRenderPass<'a> {
        let held = &mut self.held.0 .0;
        let command_encoder = held
            .get_or_insert_with(|| {
                self.pending
                    .lock()
                    .acquire(&self.render_device, self.system_name.as_str())
            })
            .encoder();
        let render_pass = command_encoder.begin_render_pass(&descriptor);
        TrackedRenderPass::new(&self.render_device, render_pass)
    }

    /// Adds a finished command buffer to be submitted later, after everything this system has
    /// recorded so far.
    pub fn add_command_buffer(&mut self, command_buffer: CommandBuffer) {
        let mut pending = self.pending.lock();
        if let Some(held) = self.held.0 .0.take() {
            pending.release(held);
        }
        pending.append(PendingCommandBuffer::Buffer(command_buffer));
    }
}

impl Drop for RenderContext<'_, '_> {
    fn drop(&mut self) {
        if let Some(held) = self.held.0 .0.take() {
            self.pending.lock().release(held);
        }
    }
}

/// A system parameter that can be used to explicitly flush pending command buffers to the render queue.
/// This is typically not necessary, as command buffers are automatically flushed at the end of each
/// render system. However, in some cases it may be useful to flush command buffers earlier.
#[derive(SystemParam)]
pub struct FlushCommands<'w> {
    pending: ResMut<'w, PendingCommandBuffers>,
    queue: Res<'w, super::RenderQueue>,
}

impl<'w> FlushCommands<'w> {
    /// Flushes all pending command buffers to the render queue.
    pub fn flush(&mut self) {
        let mut buffers = self.pending.finish().peekable();
        if buffers.peek().is_some() {
            self.queue.submit(buffers);
        }
    }
}

/// The entity corresponding to the current view being rendered.
#[derive(Resource, Debug, Clone, Copy, PartialEq, Eq, Deref, DerefMut)]
pub struct CurrentView(pub Entity);

/// A query that fetches components for the entity corresponding to the current view being rendered,
/// as defined by the [`CurrentView`] resource, equivalent to `query.get(current_view.entity())`.
pub struct ViewQuery<'w, 's, D: QueryData, F: QueryFilter = ()> {
    entity: Entity,
    item: D::Item<'w, 's>,
    _filter: PhantomData<F>,
}

impl<'w, 's, D: QueryData, F: QueryFilter> ViewQuery<'w, 's, D, F> {
    #[inline]
    pub fn entity(&self) -> Entity {
        self.entity
    }

    #[inline]
    pub fn into_inner(self) -> D::Item<'w, 's> {
        self.item
    }
}

pub struct ViewQueryState<D: QueryData, F: QueryFilter> {
    resource_id: ComponentId,
    query_state: QueryState<D, F>,
}

// SAFETY: ViewQuery accesses the CurrentView resource (read) and query components.
// Access is properly registered in init_access.
unsafe impl<'a, D: QueryData + 'static, F: QueryFilter + 'static> SystemParam
    for ViewQuery<'a, '_, D, F>
{
    type State = ViewQueryState<D, F>;
    type Item<'w, 's> = ViewQuery<'w, 's, D, F>;

    fn init_state(world: &mut World) -> Self::State {
        ViewQueryState {
            resource_id: world
                .components_registrator()
                .register_component::<CurrentView>(),
            query_state: QueryState::new(world),
        }
    }

    fn init_access(
        state: &Self::State,
        system_meta: &mut SystemMeta,
        system_access: &mut SystemAccess,
        world: &mut World,
    ) {
        let component_access_set = system_access.require_shared_access::<Self>(system_meta);
        component_access_set.add_resource_read(state.resource_id);

        <Query<'_, '_, D, F> as SystemParam>::init_access(
            &state.query_state,
            system_meta,
            system_access,
            world,
        );
    }

    #[inline]
    unsafe fn get_param<'w, 's>(
        state: &'s mut Self::State,
        _system_meta: &SystemMeta,
        world: UnsafeWorldCell<'w>,
        _change_tick: Tick,
    ) -> Result<Self::Item<'w, 's>, SystemParamValidationError> {
        // SAFETY: We have registered resource read access in init_access
        let current_view = unsafe { world.get_resource::<CurrentView>() };

        let Some(current_view) = current_view else {
            return Err(SystemParamValidationError::skipped::<Self>(
                "CurrentView resource not present",
            ));
        };

        let entity = current_view.entity();

        // SAFETY: Query state access is properly registered in init_access.
        // The caller ensures the world matches the one used in init_state.
        let item = unsafe { state.query_state.get_unchecked(world, entity) }.map_err(|_| {
            SystemParamValidationError::skipped::<Self>("Current view entity does not match query")
        })?;

        Ok(ViewQuery {
            entity,
            item,
            _filter: PhantomData,
        })
    }
}

// SAFETY: ViewQuery with ReadOnlyQueryData only reads from the world.
unsafe impl<'w, 's, D: bevy_ecs::query::ReadOnlyQueryData + 'static, F: QueryFilter + 'static>
    bevy_ecs::system::ReadOnlySystemParam for ViewQuery<'w, 's, D, F>
{
}
