//! Recover GNU C `asm` from rustc_public's Debug dumps of MIR inline assembly.

#[derive(Clone, Debug)]
pub enum Piece {
    Lit(String),
    Placeholder { idx: usize, modifier: Option<char> },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OpKind {
    In,
    Out,
    InOut,
    Other,
}

#[derive(Clone, Debug)]
pub struct ParsedOp {
    pub kind: OpKind,
    pub late: bool,
    pub class: String,
    pub explicit_reg: Option<String>,
    pub has_place: bool,
    pub has_value: bool,
}

#[derive(Clone, Debug)]
pub struct PlannedAsm {
    pub template: String,
    pub outputs: Vec<OutSlot>,
    pub inputs: Vec<InSlot>,
    pub clobbers: Vec<String>,
}

#[derive(Clone, Debug)]
pub struct OutSlot {
    pub rust_idx: usize,
    pub constraint: String,
}

#[derive(Clone, Debug)]
pub struct InSlot {
    pub rust_idx: usize,
    pub constraint: String,
}

pub fn plan(
    template: &str,
    ops: &[ParsedOp],
    options: &str,
    x86_64: bool,
) -> Result<PlannedAsm, String> {
    let pieces =
        parse_template(template).ok_or_else(|| "could not parse asm template".to_string())?;
    let att = option_set(options, "ATT_SYNTAX");
    let nomem = option_set(options, "NOMEM");
    let preserves_flags = option_set(options, "PRESERVES_FLAGS");
    let x86 = ops.iter().any(|o| {
        o.class.contains("reg")
            || o.explicit_reg.as_deref().is_some_and(|r| {
                r.starts_with('x')
                    || r.starts_with('y')
                    || r.starts_with('z')
                    || r.starts_with('r')
                    || [
                        "ax", "bx", "cx", "dx", "si", "di", "bp", "sp", "al", "ah", "bl",
                    ]
                    .contains(&r)
            })
    });

    let mut outputs = Vec::new();
    let mut inputs = Vec::new();
    let mut clobbers = Vec::new();
    let mut gcc_index = vec![usize::MAX; ops.len()];

    for (i, op) in ops.iter().enumerate() {
        match op.kind {
            OpKind::Out if op.explicit_reg.is_some() && !op.has_place => {
                if let Some(reg) = &op.explicit_reg {
                    clobbers.push(reg.clone());
                }
            }
            OpKind::Out | OpKind::InOut => {
                let cons = if op.kind == OpKind::InOut {
                    inout_constraint(op)
                } else {
                    out_constraint(op)
                };
                gcc_index[i] = outputs.len();
                outputs.push(OutSlot {
                    rust_idx: i,
                    constraint: cons,
                });
            }
            OpKind::In => {}
            OpKind::Other => {
                return Err("asm const/sym/label operands are not yet supported".into());
            }
        }
    }

    for (i, op) in ops.iter().enumerate() {
        if op.kind == OpKind::In {
            gcc_index[i] = outputs.len() + inputs.len();
            inputs.push(InSlot {
                rust_idx: i,
                constraint: in_constraint(op),
            });
        }
    }

    let mut tmpl = String::new();
    if x86 && !att {
        tmpl.push_str(".intel_syntax noprefix\n\t");
    }
    for piece in pieces {
        match piece {
            Piece::Lit(s) => {
                for c in s.chars() {
                    match c {
                        '%' => tmpl.push_str("%%"),
                        '{' => tmpl.push_str("%{"),
                        '}' => tmpl.push_str("%}"),
                        _ => tmpl.push(c),
                    }
                }
            }
            Piece::Placeholder { idx, modifier } => {
                let gcc = *gcc_index.get(idx).ok_or("asm placeholder out of range")?;
                if gcc == usize::MAX {
                    return Err("asm placeholder refers to a dropped operand".into());
                }
                let class = ops.get(idx).map(|o| o.class.as_str()).unwrap_or("reg");
                tmpl.push('%');
                if let Some(m) = modifier_to_gcc(class, modifier, x86_64) {
                    tmpl.push(m);
                }
                tmpl.push_str(&gcc.to_string());
            }
        }
    }
    if x86 && !att {
        tmpl.push_str("\n\t.att_syntax prefix");
    }

    if !preserves_flags {
        clobbers.push("cc".into());
    }
    if !nomem {
        clobbers.push("memory".into());
    }

    Ok(PlannedAsm {
        template: tmpl,
        outputs,
        inputs,
        clobbers,
    })
}

pub fn parse_operand_raw(raw: &str) -> ParsedOp {
    let kind = if raw.starts_with("InOut") {
        OpKind::InOut
    } else if raw.starts_with("Out") {
        OpKind::Out
    } else if raw.starts_with("In {") || raw.starts_with("In{") {
        OpKind::In
    } else {
        OpKind::Other
    };
    let late = raw.contains("late: true");
    let explicit_reg =
        capture_between(raw, "Reg(X86(", ")").or_else(|| capture_between(raw, "Reg(AArch64(", ")"));
    let class = capture_between(raw, "RegClass(X86(", ")")
        .or_else(|| capture_between(raw, "RegClass(AArch64(", ")"))
        .or_else(|| capture_between(raw, "RegClass(Arm(", ")"))
        .or_else(|| capture_between(raw, "RegClass(RiscV(", ")"))
        .unwrap_or_else(|| "reg".into());
    ParsedOp {
        kind,
        late,
        class,
        explicit_reg,
        has_place: false,
        has_value: false,
    }
}

pub fn parse_template(s: &str) -> Option<Vec<Piece>> {
    let s = s.trim();
    let s = s.strip_prefix('[')?.strip_suffix(']')?.trim();
    if s.is_empty() {
        return Some(Vec::new());
    }
    let mut rest = s;
    let mut out = Vec::new();
    loop {
        rest = rest.trim_start_matches([',', ' ']);
        if rest.is_empty() {
            break;
        }
        if let Some(r) = rest.strip_prefix("String(") {
            let (lit, after) = parse_debug_string(r)?;
            let after = after.strip_prefix(')')?;
            out.push(Piece::Lit(lit));
            rest = after;
        } else if let Some(r) = rest.strip_prefix("Placeholder {") {
            let (body, after) = split_braces(r)?;
            let idx = field_usize(body, "operand_idx:")?;
            let modifier = if body.contains("modifier: None") {
                None
            } else {
                field_char(body, "modifier: Some(")
            };
            out.push(Piece::Placeholder { idx, modifier });
            rest = after;
        } else {
            return None;
        }
    }
    Some(out)
}

fn option_set(options: &str, name: &str) -> bool {
    options.split('|').any(|p| p.trim() == name)
}

fn out_constraint(op: &ParsedOp) -> String {
    let c = class_constraint(&op.class);
    let early = if op.late { "" } else { "&" };
    if let Some(reg) = &op.explicit_reg {
        format!("={early}r@{reg}")
    } else {
        format!("={early}{c}")
    }
}

fn inout_constraint(op: &ParsedOp) -> String {
    let c = class_constraint(&op.class);
    let early = if op.late { "" } else { "&" };
    if let Some(reg) = &op.explicit_reg {
        format!("+{early}r@{reg}")
    } else {
        format!("+{early}{c}")
    }
}

fn in_constraint(op: &ParsedOp) -> String {
    let c = class_constraint(&op.class);
    if let Some(reg) = &op.explicit_reg {
        format!("r@{reg}")
    } else {
        c.to_string()
    }
}

fn class_constraint(class: &str) -> &'static str {
    match class {
        "reg_abcd" => "Q",
        "reg_byte" => "q",
        "xmm_reg" | "ymm_reg" => "x",
        "zmm_reg" => "v",
        "kreg" => "Yk",
        "freg" => "f",
        "vreg" => "w",
        _ => "r",
    }
}

fn modifier_to_gcc(class: &str, modifier: Option<char>, _x86_64: bool) -> Option<char> {
    match class {
        "reg" | "reg_abcd" => match modifier {
            None => None,
            Some('l') => Some('b'),
            Some('h') => Some('h'),
            Some('x') => Some('w'),
            Some('e') => Some('k'),
            Some('r') => Some('q'),
            _ => None,
        },
        "xmm_reg" => Some(match modifier {
            Some('y') => 't',
            Some('z') => 'g',
            _ => 'x',
        }),
        "ymm_reg" => Some(match modifier {
            Some('x') => 'x',
            Some('z') => 'g',
            _ => 't',
        }),
        "zmm_reg" => Some(match modifier {
            Some('x') => 'x',
            Some('y') => 't',
            _ => 'g',
        }),
        _ => None,
    }
}

fn capture_between(s: &str, start: &str, end: &str) -> Option<String> {
    let i = s.find(start)?;
    let rest = &s[i + start.len()..];
    let j = rest.find(end)?;
    Some(rest[..j].trim().to_string())
}

fn split_braces(s: &str) -> Option<(&str, &str)> {
    let mut depth = 1usize;
    for (i, c) in s.char_indices() {
        match c {
            '{' => depth += 1,
            '}' => {
                depth -= 1;
                if depth == 0 {
                    return Some((&s[..i], &s[i + 1..]));
                }
            }
            _ => {}
        }
    }
    None
}

fn field_usize(body: &str, key: &str) -> Option<usize> {
    let i = body.find(key)?;
    let rest = body[i + key.len()..].trim_start();
    let n: String = rest.chars().take_while(|c| c.is_ascii_digit()).collect();
    n.parse().ok()
}

fn field_char(body: &str, key: &str) -> Option<char> {
    let i = body.find(key)?;
    let rest = body[i + key.len()..].trim_start();
    let rest = rest.strip_prefix('\'')?;
    rest.chars().next()
}

fn parse_debug_string(s: &str) -> Option<(String, &str)> {
    let s = s.strip_prefix('"')?;
    let mut out = String::new();
    let mut chars = s.char_indices();
    while let Some((i, c)) = chars.next() {
        match c {
            '"' => return Some((out, &s[i + 1..])),
            '\\' => {
                let (_, e) = chars.next()?;
                match e {
                    'n' => out.push('\n'),
                    't' => out.push('\t'),
                    'r' => out.push('\r'),
                    '0' => out.push('\0'),
                    '\\' | '"' | '\'' => out.push(e),
                    _ => out.push(e),
                }
            }
            _ => out.push(c),
        }
    }
    None
}

pub fn encode_slots(plan: &PlannedAsm) -> (String, String, String, u32) {
    let outs: Vec<String> = plan.outputs.iter().map(|o| o.constraint.clone()).collect();
    let ins: Vec<String> = plan.inputs.iter().map(|i| i.constraint.clone()).collect();
    let mut cons = outs;
    cons.extend(ins);
    (
        plan.template.clone(),
        cons.join("|"),
        plan.clobbers.join("|"),
        plan.outputs.len() as u32,
    )
}
