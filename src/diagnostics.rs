//! Span-accurate error reporting for MIR-to-`rc` lowering, built on
//! `annotate-snippets` for source-anchored rendering and `rootcause` for the
//! aggregate report handed back to the driver.

use annotate_snippets::{AnnotationKind, Level, Renderer, Snippet};
use rootcause::Report;
use rustc_public::ty::Span;
use std::collections::HashMap;

struct RawDiagnostic {
    span: Span,
    message: String,
}

/// Collects every lowering error across a translation run so one invocation
/// reports every unsupported construct instead of failing on the first one.
#[derive(Default)]
pub struct Diagnostics {
    errors: Vec<RawDiagnostic>,
    file_cache: HashMap<String, Option<String>>,
}

impl Diagnostics {
    pub fn push(&mut self, span: Span, message: impl Into<String>) {
        self.errors.push(RawDiagnostic {
            span,
            message: message.into(),
        });
    }

    pub fn is_empty(&self) -> bool {
        self.errors.is_empty()
    }

    pub fn len(&self) -> usize {
        self.errors.len()
    }

    /// Renders every collected error into one `rootcause` report, or `None`
    /// if nothing was collected.
    pub fn into_report(mut self) -> Option<Report> {
        if self.errors.is_empty() {
            return None;
        }
        let count = self.errors.len();
        let renderer = Renderer::plain();
        let mut report: Report<String> = rootcause::report!(format!(
            "{count} lowering error{}",
            if count == 1 { "" } else { "s" }
        ));
        for diag in std::mem::take(&mut self.errors) {
            let rendered = self.render_one(&diag, &renderer);
            report = report.attach(rendered);
        }
        Some(report.into_dynamic())
    }

    fn render_one(&mut self, diag: &RawDiagnostic, renderer: &Renderer) -> String {
        let filename = diag.span.get_filename();
        let source = self
            .file_cache
            .entry(filename.clone())
            .or_insert_with(|| std::fs::read_to_string(&filename).ok())
            .clone();

        let Some(source) = source else {
            // Synthetic/macro-expanded span with no readable backing file: fall
            // back to rustc's own pre-rendered "file:line:col" location string.
            return format!("{}: {}", diag.span.diagnostic(), diag.message);
        };

        let lines = diag.span.get_lines();
        let byte_range = line_col_range_to_byte_range(&source, &lines);

        let title = Level::ERROR.primary_title(&diag.message).element(
            Snippet::source(&source)
                .path(&filename)
                .line_start(lines.start_line)
                .fold(true)
                .annotation(
                    AnnotationKind::Primary
                        .span(byte_range)
                        .label(&diag.message),
                ),
        );
        renderer.render(&[title]).to_string()
    }
}

/// Converts 1-based (line, col) coordinates into a byte offset range into
/// `source`, clamping to the source's bounds so a malformed span degrades to
/// an empty annotation instead of panicking.
fn line_col_range_to_byte_range(
    source: &str,
    lines: &rustc_public::ty::LineInfo,
) -> std::ops::Range<usize> {
    let line_start_byte = |line_1based: usize| -> usize {
        source
            .split_inclusive('\n')
            .take(line_1based.saturating_sub(1))
            .map(|l| l.len())
            .sum()
    };
    let start = line_start_byte(lines.start_line) + lines.start_col.saturating_sub(1);
    let end = line_start_byte(lines.end_line) + lines.end_col.saturating_sub(1);
    let start = start.min(source.len());
    let end = end.min(source.len()).max(start);
    start..end
}
