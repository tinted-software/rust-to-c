fn double(x: i32) -> i32 {
    x + x
}

pub fn compute() -> i32 {
    let a = double(5);
    let b = double(a);
    b + 1
}
