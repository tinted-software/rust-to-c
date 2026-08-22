enum Lane {
    Left = 1,
    Right = 4,
}

pub fn compute() -> i32 {
    let x = Lane::Right;
    match x {
        Lane::Left => 10,
        Lane::Right => 20,
    }
}
