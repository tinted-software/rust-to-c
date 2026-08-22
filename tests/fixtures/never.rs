fn boom() -> ! {
    loop {}
}

pub fn compute() -> i32 {
    if 0 == 1 {
        boom();
    }
    5
}
