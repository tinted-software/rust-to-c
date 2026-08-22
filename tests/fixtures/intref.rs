fn add_ref(x: &usize) -> i32 {
    *x as i32
}

pub fn compute() -> i32 {
    add_ref(&3usize) + add_ref(&4usize)
}
