struct Point {
    x: i32,
    y: i32,
}

pub fn compute() -> i32 {
    let p = Point { x: 3, y: 4 };
    let t = (p.x, p.y);
    t.0 + t.1
}
