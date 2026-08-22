unsafe extern "C" {
    fn rust_to_c_add(a: i32, b: i32) -> i32;
}

pub fn compute() -> i32 {
    unsafe { rust_to_c_add(3, 4) }
}
