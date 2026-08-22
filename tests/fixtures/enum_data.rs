enum E {
    A,
    B(i32),
    C(i32, i32),
}

pub fn compute() -> i32 {
    let x = E::C(3, 4);
    match x {
        E::A => 0,
        E::B(n) => n,
        E::C(a, b) => a + b,
    }
}
