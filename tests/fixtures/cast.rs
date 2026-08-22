pub fn compute() -> i32 {
    let big: i64 = 1000;
    let truncated: i32 = big as i32;
    let flag: bool = truncated > 500;
    let flag_as_int: i32 = flag as i32;
    let narrowed: u8 = (truncated as u8) & 0xFF;
    (narrowed as i32) + flag_as_int
}
