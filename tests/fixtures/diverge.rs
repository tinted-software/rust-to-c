unsafe extern "C" {
    fn abort() -> !;
}

pub fn compute() -> i32 {
    if 0 == 1 {
        unsafe { abort() }
    }
    4
}
