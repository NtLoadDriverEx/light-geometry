//! Periodic-table metadata. Cells use n = Z (atomic number).

pub const COUNT: u32 = 118;

pub const SYMBOLS: [&str; 118] = [
    "H", "He", "Li", "Be", "B", "C", "N", "O", "F", "Ne", "Na", "Mg", "Al", "Si", "P", "S", "Cl", "Ar",
    "K", "Ca", "Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn", "Ga", "Ge", "As", "Se", "Br", "Kr",
    "Rb", "Sr", "Y", "Zr", "Nb", "Mo", "Tc", "Ru", "Rh", "Pd", "Ag", "Cd", "In", "Sn", "Sb", "Te", "I", "Xe",
    "Cs", "Ba", "La", "Ce", "Pr", "Nd", "Pm", "Sm", "Eu", "Gd", "Tb", "Dy", "Ho", "Er", "Tm", "Yb", "Lu",
    "Hf", "Ta", "W", "Re", "Os", "Ir", "Pt", "Au", "Hg", "Tl", "Pb", "Bi", "Po", "At", "Rn",
    "Fr", "Ra", "Ac", "Th", "Pa", "U", "Np", "Pu", "Am", "Cm", "Bk", "Cf", "Es", "Fm", "Md", "No", "Lr",
    "Rf", "Db", "Sg", "Bh", "Hs", "Mt", "Ds", "Rg", "Cn", "Nh", "Fl", "Mc", "Lv", "Ts", "Og",
];

pub const NAMES: [&str; 118] = [
    "Hydrogen", "Helium", "Lithium", "Beryllium", "Boron", "Carbon", "Nitrogen", "Oxygen", "Fluorine", "Neon",
    "Sodium", "Magnesium", "Aluminium", "Silicon", "Phosphorus", "Sulfur", "Chlorine", "Argon", "Potassium", "Calcium",
    "Scandium", "Titanium", "Vanadium", "Chromium", "Manganese", "Iron", "Cobalt", "Nickel", "Copper", "Zinc",
    "Gallium", "Germanium", "Arsenic", "Selenium", "Bromine", "Krypton", "Rubidium", "Strontium", "Yttrium", "Zirconium",
    "Niobium", "Molybdenum", "Technetium", "Ruthenium", "Rhodium", "Palladium", "Silver", "Cadmium", "Indium", "Tin",
    "Antimony", "Tellurium", "Iodine", "Xenon", "Caesium", "Barium", "Lanthanum", "Cerium", "Praseodymium", "Neodymium",
    "Promethium", "Samarium", "Europium", "Gadolinium", "Terbium", "Dysprosium", "Holmium", "Erbium", "Thulium", "Ytterbium",
    "Lutetium", "Hafnium", "Tantalum", "Tungsten", "Rhenium", "Osmium", "Iridium", "Platinum", "Gold", "Mercury",
    "Thallium", "Lead", "Bismuth", "Polonium", "Astatine", "Radon", "Francium", "Radium", "Actinium", "Thorium",
    "Protactinium", "Uranium", "Neptunium", "Plutonium", "Americium", "Curium", "Berkelium", "Californium", "Einsteinium", "Fermium",
    "Mendelevium", "Nobelium", "Lawrencium", "Rutherfordium", "Dubnium", "Seaborgium", "Bohrium", "Hassium", "Meitnerium", "Darmstadtium",
    "Roentgenium", "Copernicium", "Nihonium", "Flerovium", "Moscovium", "Livermorium", "Tennessine", "Oganesson",
];

pub fn symbol(z: u32) -> &'static str {
    SYMBOLS[z as usize - 1]
}

pub fn name(z: u32) -> &'static str {
    NAMES[z as usize - 1]
}

/// Vertical gap, in cell pitches, between period 7 and the f-block rows.
pub const F_GAP: f32 = 0.45;
/// Table height in cell pitches: 7 periods, the gap, 2 f-block rows.
pub const ROWS: f32 = 9. + F_GAP;

/// (column, row) in cell pitches; La–Lu and Ac–Lr sit in the detached f-block rows.
pub fn position(z: u32) -> (f32, f32) {
    let (col, row) = match z {
        1 => (0, 0),
        2 => (17, 0),
        3..=4 => (z - 3, 1),
        5..=10 => (z + 7, 1),
        11..=12 => (z - 11, 2),
        13..=18 => (z - 1, 2),
        19..=36 => (z - 19, 3),
        37..=54 => (z - 37, 4),
        55..=56 => (z - 55, 5),
        57..=71 => return ((z - 55) as f32, 7. + F_GAP),
        72..=86 => (z - 69, 5),
        87..=88 => (z - 87, 6),
        89..=103 => return ((z - 87) as f32, 8. + F_GAP),
        104..=118 => (z - 101, 6),
        _ => panic!("no element {z}"),
    };
    (col as f32, row as f32)
}

/// "2²·3" style prime factorization.
pub fn factorization(factors: &[(u32, u32)]) -> String {
    const SUP: [char; 10] = ['⁰', '¹', '²', '³', '⁴', '⁵', '⁶', '⁷', '⁸', '⁹'];
    if factors.is_empty() {
        return "1".into();
    }
    factors
        .iter()
        .map(|&(p, a)| {
            let exp: String = if a == 1 { String::new() } else { a.to_string().chars().map(|c| SUP[c as usize - '0' as usize]).collect() };
            format!("{p}{exp}")
        })
        .collect::<Vec<_>>()
        .join("·")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_element_has_a_distinct_cell() {
        let mut seen = std::collections::HashSet::new();
        for z in 1..=COUNT {
            let (c, r) = position(z);
            assert!((0. ..18.).contains(&c) && (0. ..ROWS).contains(&r), "{z}");
            assert!(seen.insert(((c * 10.) as i32, (r * 10.) as i32)), "{z} collides");
        }
    }
}
