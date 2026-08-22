const S: &&str = &"ab";

pub fn compute() -> i32 {
    S.len() as i32
}
