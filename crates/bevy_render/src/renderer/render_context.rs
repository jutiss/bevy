use crate::diagnostic::internal::DiagnosticsRecorder;
use crate::render_phase::TrackedRenderPass;
use crate::render_resource::{CommandEncoder, RenderPassDescriptor};
use crate::renderer::{wgpu_wrapper, RenderDevice};
use alloc::borrow::Cow;
use bevy_derive::{Deref, DerefMut};
use bevy_ecs::change_detection::Tick;
use bevy_ecs::component::ComponentId;
use bevy_ecs::error::{BevyError, ErrorContext};
use bevy_ecs::prelude::*;
use bevy_ecs::query::{QueryData, QueryFilter, QueryState};
use bevy_ecs::schedule::{FixedBitSet, SingleThreadedExecutor, SystemExecutor, SystemSchedule};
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
use std::sync::{Mutex, PoisonError};
use wgpu::CommandBuffer;

#[derive(Default)]
struct PendingCommandBuffersInner {
    commands: Vec<PendingCommandBuffer>,
}

enum PendingCommandBuffer {
    Buffer(CommandBuffer),
    Encoder {
        encoder: CommandEncoder,
        #[cfg(feature = "trace")]
        name: Cow<'static, str>,
    },
}

wgpu_wrapper!(struct WgpuPendingCommandBuffersInner(PendingCommandBuffersInner));

/// A resource that holds command buffers and encoders that are pending submission to the render queue.
#[derive(Resource)]
pub struct PendingCommandBuffers(WgpuPendingCommandBuffersInner);

impl Default for PendingCommandBuffers {
    fn default() -> Self {
        Self(WgpuPendingCommandBuffersInner::new(
            PendingCommandBuffersInner::default(),
        ))
    }
}

impl PendingCommandBuffers {
    pub fn push(&mut self, buffers: impl IntoIterator<Item = CommandBuffer>) {
        self.0
            .commands
            .extend(buffers.into_iter().map(PendingCommandBuffer::Buffer));
    }

    fn append(&mut self, commands: &mut Vec<PendingCommandBuffer>) {
        self.0.commands.append(commands);
    }

    pub fn push_encoder(&mut self, encoder: CommandEncoder, name: impl Into<Cow<'static, str>>) {
        #[cfg(not(feature = "trace"))]
        let _ = name;

        self.0.commands.push(PendingCommandBuffer::Encoder {
            encoder,
            #[cfg(feature = "trace")]
            name: name.into(),
        });
    }

    pub fn finish(&mut self) -> impl Iterator<Item = CommandBuffer> {
        #[cfg(feature = "trace")]
        let _finish_command_buffers_span = info_span!("finish_command_buffers").entered();

        let commands = self.0.commands.drain(..);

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
        self.0.commands.is_empty()
    }

    pub fn len(&self) -> usize {
        self.0.commands.len()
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

/// Runs a camera schedule in topological order, batching deferred recording between sync points.
/// Replacing this executor (including with a parallel executor) restores per-system recording.
pub struct CameraExecutor(SingleThreadedExecutor);

impl Default for CameraExecutor {
    fn default() -> Self {
        Self(SingleThreadedExecutor::new())
    }
}

impl SystemExecutor for CameraExecutor {
    fn init(&mut self, schedule: &SystemSchedule) {
        self.0.init(schedule);
    }

    fn run(
        &mut self,
        schedule: &mut SystemSchedule,
        world: &mut World,
        skip: Option<&FixedBitSet>,
        handler: fn(BevyError, ErrorContext),
    ) {
        let previous = world.remove_resource::<CameraBatch>();
        world.insert_resource(CameraBatch::default());
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            self.0.run(schedule, world, skip, handler);
        }));
        world.remove_resource::<CameraBatch>();
        if let Some(previous) = previous {
            world.insert_resource(previous);
        }
        if let Err(error) = result {
            std::panic::resume_unwind(error);
        }
    }

    fn set_apply_final_deferred(&mut self, value: bool) {
        self.0.set_apply_final_deferred(value);
    }
}

// Keep the batch separate from PendingCommandBuffers until ApplyDeferred. In particular,
// direct pushes and FlushCommands must only see work that has already been applied.
#[derive(Resource, Clone)]
struct CameraBatch(std::sync::Arc<Mutex<WgpuRenderContextStateInner>>);

impl Default for CameraBatch {
    fn default() -> Self {
        Self(std::sync::Arc::new(Mutex::new(WgpuRenderContextStateInner::new(
            RenderContextStateInner::default(),
        ))))
    }
}

impl CameraBatch {
    fn lock(&self) -> std::sync::MutexGuard<'_, WgpuRenderContextStateInner> {
        self.0.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

#[derive(Default)]
struct RenderContextStateInner {
    uses: usize,
    command_encoder: Option<CommandEncoder>,
    commands: Vec<PendingCommandBuffer>,
    render_device: Option<RenderDevice>,
}

impl RenderContextStateInner {
    fn flush_encoder(&mut self) {
        if let Some(encoder) = self.command_encoder.take() {
            self.commands.push(PendingCommandBuffer::Encoder {
                encoder,
                #[cfg(feature = "trace")]
                name: "RenderContextState::flush_encoder".into(),
            });
        }
    }
}

wgpu_wrapper!(struct WgpuRenderContextStateInner(RenderContextStateInner));

/// A resource that holds the current render context state, including command encoder and command buffers.
/// This is used internally by the [`RenderContext`] system parameter. Implements [`SystemBuffer`] to
/// append command buffers and unfinished encoders in topological system order. Pending encoders are
/// finished in parallel immediately before submission.
pub struct RenderContextState(WgpuRenderContextStateInner, Option<CameraBatch>);

impl Default for RenderContextState {
    fn default() -> Self {
        Self(
            WgpuRenderContextStateInner::new(RenderContextStateInner::default()),
            None,
        )
    }
}

impl RenderContextState {
    fn flush_encoder(&mut self) {
        self.0.flush_encoder();
    }

    fn command_encoder(&mut self, label: &str) -> &mut CommandEncoder {
        let render_device = self
            .0
            .render_device
            .clone()
            .expect("RenderDevice must be set before accessing command_encoder");

        self.0.command_encoder.get_or_insert_with(|| {
            render_device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some(label) })
        })
    }
}

impl SystemBuffer for RenderContextState {
    fn queue(&mut self, _system_meta: &SystemMeta, mut world: DeferredWorld) {
        #[cfg(feature = "trace")]
        let _span =
            info_span!("RenderContextState::apply", system = %_system_meta.name()).entered();

        let batch = self.1.take();
        let mut shared = batch.as_ref().map(CameraBatch::lock);
        let inner = &mut **shared.as_deref_mut().unwrap_or(&mut self.0);
        inner.uses = 0;

        inner.flush_encoder();

        #[cfg(feature = "trace")]
        for command in &mut inner.commands {
            if let PendingCommandBuffer::Encoder { name, .. } = command {
                *name = _system_meta.name().clone().into();
            }
        }

        if !inner.commands.is_empty() {
            let mut pending = world.resource_mut::<PendingCommandBuffers>();
            pending.append(&mut inner.commands);
        }

        inner.render_device = None;
    }
}

/// A system parameter that provides access to a command encoder and render device for issuing
/// rendering commands inside any system running beneath the root [`super::RenderGraph`] schedule in the
/// [`super::render_system`] system.
#[derive(SystemParam)]
pub struct RenderContext<'w, 's> {
    state: Deferred<'s, RenderContextState>,
    batch: Option<Res<'w, CameraBatch>>,
    system_name: SystemName,
    render_device: Res<'w, RenderDevice>,
    diagnostics_recorder: Option<Res<'w, DiagnosticsRecorder>>,
}

impl Drop for RenderContext<'_, '_> {
    fn drop(&mut self) {
        if self.state.0.render_device.is_some() && let Some(batch) = self.state.1.take() {
            let inner = &mut *self.state.0;
            // Four uses balanced finish parallelism against queue overhead in the town view.
            if inner.uses >= 4 {
                inner.flush_encoder();
                inner.uses = 0;
            }
            let mut shared = batch.lock();
            core::mem::swap(&mut self.state.0, &mut *shared);
            drop(shared);
            self.state.1 = Some(batch);
        }
    }
}

impl<'w, 's> RenderContext<'w, 's> {
    fn ensure_device(&mut self) {
        if self.state.0.render_device.is_none() {
            if let Some(batch) = &self.batch {
                let mut shared = batch.lock();
                core::mem::swap(&mut self.state.0, &mut *shared);
                self.state.1 = Some((**batch).clone());
            }
            self.state.0.render_device = Some(self.render_device.clone());
        }
        self.state.0.uses += 1;
    }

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
        self.ensure_device();
        self.state.command_encoder(self.system_name.as_str())
    }

    /// Begins a tracked render pass with the given descriptor.
    pub fn begin_tracked_render_pass<'a>(
        &'a mut self,
        descriptor: RenderPassDescriptor<'_>,
    ) -> TrackedRenderPass<'a> {
        self.ensure_device();

        let command_encoder = self.state.0.command_encoder.get_or_insert_with(|| {
            self.render_device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some(self.system_name.as_str()),
                })
        });

        let render_pass = command_encoder.begin_render_pass(&descriptor);
        TrackedRenderPass::new(&self.render_device, render_pass)
    }

    /// Adds a finished command buffer to be submitted later.
    pub fn add_command_buffer(&mut self, command_buffer: CommandBuffer) {
        self.ensure_device();
        self.state.flush_encoder();
        self.state.0.uses = 0;
        self.state
            .0
            .commands
            .push(PendingCommandBuffer::Buffer(command_buffer));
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

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests {
    use super::*;
    use crate::renderer::RenderQueue;

    fn world() -> World {
        ComputeTaskPool::get_or_init(bevy_tasks::TaskPool::new);
        let (device, queue) = wgpu::Device::noop(&Default::default());
        let mut world = World::new();
        world.insert_resource(RenderDevice::new(device));
        world.insert_resource(RenderQueue::new(queue));
        world.init_resource::<PendingCommandBuffers>();
        world
    }

    fn record(mut ctx: RenderContext) {
        ctx.command_encoder().insert_debug_marker("test");
    }

    #[test]
    fn camera_batches_stop_at_deferred_boundaries() {
        let mut world = world();
        let mut schedule = Schedule::default();
        schedule.set_executor(CameraExecutor::default());
        schedule.add_systems((
            record,
            record,
            |mut ctx: RenderContext, mut flush: FlushCommands| {
                ctx.command_encoder().insert_debug_marker("still deferred");
                assert!(flush.pending.is_empty());
                flush.flush();
            },
            |mut pending: ResMut<PendingCommandBuffers>, device: Res<RenderDevice>| {
                pending.push([device.create_command_encoder(&Default::default()).finish()]);
                assert_eq!(pending.len(), 1);
            },
            ApplyDeferred,
            |mut ctx: RenderContext, mut flush: FlushCommands| {
                ctx.command_encoder().insert_debug_marker("next batch");
                assert_eq!(flush.pending.len(), 2);
                assert!(matches!(flush.pending.0.commands[0], PendingCommandBuffer::Buffer(_)));
                assert!(!flush.pending.is_empty());
                flush.flush();
                assert!(flush.pending.is_empty());
            },
        ).chain_ignore_deferred());
        schedule.run(&mut world);
        assert_eq!(world.resource::<PendingCommandBuffers>().len(), 1);
        assert!(!world.contains_resource::<CameraBatch>());
    }

    #[test]
    fn unwinding_before_encoder_creation_leaves_recording_available() {
        let mut world = world();
        let mut schedule = Schedule::default();
        schedule.set_executor(CameraExecutor::default());
        schedule.add_systems(|mut ctx: RenderContext| -> () {
            ctx.ensure_device();
            panic!("interrupted before encoder allocation");
        });
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            schedule.run(&mut world);
        }));
        assert!(result.is_err());
        assert!(!world.contains_resource::<CameraBatch>());
        let mut next = Schedule::default();
        next.set_executor(CameraExecutor::default());
        next.add_systems((record, record));
        next.run(&mut world);
        assert_eq!(world.resource::<PendingCommandBuffers>().len(), 1);
    }

    #[test]
    fn explicit_buffers_split_the_batch() {
        let mut world = world();
        let mut schedule = Schedule::default();
        schedule.set_executor(CameraExecutor::default());
        schedule.add_systems((
            record,
            |mut ctx: RenderContext| {
                let encoder = ctx.render_device().create_command_encoder(&Default::default());
                ctx.add_command_buffer(encoder.finish());
            },
            record,
        ).chain_ignore_deferred());
        schedule.run(&mut world);
        let pending = world.resource::<PendingCommandBuffers>();
        assert_eq!(pending.len(), 3);
        assert!(matches!(pending.0.commands[1], PendingCommandBuffer::Buffer(_)));
    }

    #[cfg(feature = "multi_threaded")]
    #[test]
    fn replacing_the_camera_executor_restores_per_system_order() {
        let mut world = world();
        let mut schedule = Schedule::default();
        schedule.set_executor(CameraExecutor::default());
        schedule.add_systems((record, record));
        schedule.run(&mut world);
        assert_eq!(world.resource_mut::<PendingCommandBuffers>().finish().count(), 1);
        schedule.set_executor(bevy_ecs::schedule::MultiThreadedExecutor::new());
        schedule.run(&mut world);
        assert_eq!(world.resource_mut::<PendingCommandBuffers>().finish().count(), 2);
    }
}
