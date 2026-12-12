use bevy_app::{App, PostUpdate, TaskPoolPlugin};
use bevy_asset::{AssetApp, AssetEventSystems, AssetPlugin, Assets};
use bevy_ecs::prelude::*;
use bevy_mesh::{Mesh, Mesh3d, PrimitiveTopology};
use bevy_pbr::{
    check_entities_needing_specialization, EntitiesNeedingSpecialization, MeshMaterial3d,
    StandardMaterial,
};

type Changes = EntitiesNeedingSpecialization<StandardMaterial>;

#[test]
fn specialization_tracks_components_assets_and_removals() {
    for other_entities in [0, 4096] {
        check_specialization(other_entities);
    }
}

fn check_specialization(other_entities: usize) {
    let mut app = App::new();
    app.add_plugins((TaskPoolPlugin::default(), AssetPlugin::default()))
        .init_asset::<Mesh>()
        .init_asset::<StandardMaterial>()
        .init_resource::<Changes>()
        .add_systems(
            PostUpdate,
            check_entities_needing_specialization::<StandardMaterial>.after(AssetEventSystems),
        );

    app.world_mut().spawn_batch(
        (0..other_entities).map(|_| (Mesh3d::default(), MeshMaterial3d::<StandardMaterial>::default())),
    );
    app.update();
    assert_eq!(app.world().resource::<Changes>().changed.len(), other_entities);

    let mesh = app
        .world_mut()
        .resource_mut::<Assets<Mesh>>()
        .add(Mesh::new(PrimitiveTopology::TriangleList, Default::default()));
    let material = app
        .world_mut()
        .resource_mut::<Assets<StandardMaterial>>()
        .add(StandardMaterial::default());
    let entity = app
        .world_mut()
        .spawn((Mesh3d(mesh.clone()), MeshMaterial3d(material.clone())))
        .id();
    app.update();
    assert_eq!(app.world().resource::<Changes>().changed, [entity]);
    app.update();
    assert!(app.world().resource::<Changes>().changed.is_empty());

    app.world_mut()
        .resource_mut::<Assets<Mesh>>()
        .get_mut(&mesh)
        .unwrap()
        .insert_attribute(Mesh::ATTRIBUTE_POSITION, vec![[0.0; 3]]);
    app.update();
    assert_eq!(app.world().resource::<Changes>().changed, [entity]);
    app.world_mut()
        .resource_mut::<Assets<StandardMaterial>>()
        .get_mut(&material)
        .unwrap()
        .metallic = 1.0;
    app.update();
    assert_eq!(app.world().resource::<Changes>().changed, [entity]);

    app.world_mut()
        .entity_mut(entity)
        .insert(MeshMaterial3d::<StandardMaterial>::default());
    app.update();
    assert_eq!(app.world().resource::<Changes>().changed, [entity]);

    app.world_mut()
        .entity_mut(entity)
        .remove::<Mesh3d>()
        .insert(Mesh3d::default());
    app.update();
    let changes = app.world().resource::<Changes>();
    assert_eq!(changes.removed, [entity]);
    assert_eq!(changes.changed, [entity]);

    app.world_mut()
        .entity_mut(entity)
        .remove::<MeshMaterial3d<StandardMaterial>>();
    app.update();
    let changes = app.world().resource::<Changes>();
    assert_eq!(changes.removed, [entity]);
    assert!(changes.changed.is_empty());
    app.update();
    assert!(app.world().resource::<Changes>().removed.is_empty());
}
