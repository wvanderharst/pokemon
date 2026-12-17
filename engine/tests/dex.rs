use vgcsim::dex::{Category, Dex, MoveFx, Target, Type, IMMUNE};

#[test]
fn loads_the_exported_dex() {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("data/dex.json");
    if !path.exists() {
        eprintln!("skipped: run scripts/gen_engine_data.js first");
        return;
    }
    let dex = Dex::load(&path).unwrap();
    let rs = dex.mv(dex.move_id("rockslide").unwrap());
    assert_eq!(rs.typ, Type::Rock);
    assert_eq!(rs.category, Category::Physical);
    assert_eq!(rs.target, Target::AllAdjacentFoes);
    assert_eq!(rs.secondaries[0].chance, 20);
    assert_eq!(dex.mv(dex.move_id("protect").unwrap()).fx, MoveFx::Protect);
    assert_eq!(dex.mv(dex.move_id("protect").unwrap()).pp, 5); // Champions change
    let chomp = dex.species_id("garchomp").unwrap();
    let mega = dex.mega_forme(chomp, dex.item_id("garchompite").unwrap()).unwrap();
    assert_eq!(dex.species(mega).id, "garchompmega");
    assert_eq!(dex.effectiveness(Type::Ground, &dex.species(dex.species_id("talonflame").unwrap()).types), IMMUNE);
    assert_eq!(dex.effectiveness(Type::Ice, &dex.species(chomp).types), 2);
}
