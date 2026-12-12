"""A small std-only Rust crate with a history: first versions, then fixes that came with their tests.

The unit tests sit in each module under ``#[cfg(test)]`` (the usual Rust layout) and the inventory also has
an integration test in ``tests/``, so generated tasks see both shapes.
"""
from __future__ import annotations

import argparse
import subprocess
from pathlib import Path

CARGO = """[package]
name = "tally"
version = "0.1.0"
edition = "2021"

[dependencies]
"""

LIB = """//! Small helpers for a shop's back office: text, numbers, dates, durations, stock.

pub mod calendar;
pub mod duration;
pub mod inventory;
pub mod ranges;
pub mod stats;
pub mod text;
"""

# module -> (code, unit tests, [(fixed, first version)]): the first commit has the first versions
MODULES: dict[str, tuple[str, str, list[tuple[str, str]]]] = {
    "text": ('''/// Lowercase words joined by single dashes; anything not a letter or digit separates words.
pub fn slugify(s: &str) -> String {
    let mut out = String::new();
    let mut pending = false;
    for c in s.chars() {
        if c.is_ascii_alphanumeric() {
            if pending && !out.is_empty() {
                out.push('-');
            }
            out.push(c.to_ascii_lowercase());
            pending = false;
        } else {
            pending = true;
        }
    }
    out
}

/// At most `max` characters; a cut string ends in "..." within the limit.
pub fn truncate(s: &str, max: usize) -> String {
    let n = s.chars().count();
    if n <= max {
        return s.to_string();
    }
    if max < 3 {
        return s.chars().take(max).collect();
    }
    let mut out: String = s.chars().take(max - 3).collect();
    out.push_str("...");
    out
}

/// Greedy word wrap: lines no longer than `width` unless a single word is.
pub fn wrap(s: &str, width: usize) -> Vec<String> {
    let mut lines = Vec::new();
    let mut line = String::new();
    for word in s.split_whitespace() {
        if !line.is_empty() && line.len() + 1 + word.len() > width {
            lines.push(line);
            line = String::new();
        }
        if !line.is_empty() {
            line.push(' ');
        }
        line.push_str(word);
    }
    if !line.is_empty() {
        lines.push(line);
    }
    lines
}
''', '''#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn slugify_collapses_separators() {
        assert_eq!(slugify("  Hello,  World! "), "hello-world");
        assert_eq!(slugify("Rust 2021 Edition"), "rust-2021-edition");
        assert_eq!(slugify("---"), "");
    }

    #[test]
    fn truncate_keeps_short_strings() {
        assert_eq!(truncate("short", 10), "short");
        assert_eq!(truncate("exact", 5), "exact");
    }

    #[test]
    fn truncate_marks_cut_strings() {
        assert_eq!(truncate("abcdefghij", 8), "abcde...");
        assert_eq!(truncate("abcdef", 2), "ab");
    }

    #[test]
    fn wrap_breaks_on_width() {
        assert_eq!(wrap("the quick brown fox", 10), vec!["the quick", "brown fox"]);
        assert_eq!(wrap("a bb ccc", 4), vec!["a bb", "ccc"]);
        assert_eq!(wrap("unbreakable", 4), vec!["unbreakable"]);
        assert!(wrap("   ", 5).is_empty());
    }
}
''', [("            if pending && !out.is_empty() {\n", "            if pending {\n"),
      ("    if n <= max {", "    if n < max {")]),

    "stats": ('''/// The arithmetic mean, None for no values.
pub fn mean(values: &[f64]) -> Option<f64> {
    if values.is_empty() {
        return None;
    }
    let sum: f64 = values.iter().sum();
    Some(sum / values.len() as f64)
}

/// The middle value; the mean of the two middle values for an even count.
pub fn median(values: &[f64]) -> Option<f64> {
    if values.is_empty() {
        return None;
    }
    let mut v = values.to_vec();
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let mid = v.len() / 2;
    if v.len() % 2 == 0 {
        Some((v[mid - 1] + v[mid]) / 2.0)
    } else {
        Some(v[mid])
    }
}

/// Means of each run of `window` consecutive values (none when there are fewer values).
pub fn moving_average(values: &[f64], window: usize) -> Vec<f64> {
    if window == 0 || values.len() < window {
        return Vec::new();
    }
    let mut out = Vec::new();
    let mut sum: f64 = values[..window].iter().sum();
    out.push(sum / window as f64);
    for i in window..values.len() {
        sum += values[i];
        sum -= values[i - window];
        out.push(sum / window as f64);
    }
    out
}

/// How many values fall in each of `buckets` equal-width bins from `lo` to `hi` (out of range: clamped).
pub fn histogram(values: &[f64], lo: f64, hi: f64, buckets: usize) -> Vec<usize> {
    let mut counts = vec![0; buckets];
    if buckets == 0 || hi <= lo {
        return counts;
    }
    let width = (hi - lo) / buckets as f64;
    for &x in values {
        let mut i = ((x - lo) / width).floor() as i64;
        if i < 0 {
            i = 0;
        }
        if i >= buckets as i64 {
            i = buckets as i64 - 1;
        }
        counts[i as usize] += 1;
    }
    counts
}
''', '''#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mean_of_values() {
        assert_eq!(mean(&[1.0, 2.0, 6.0]), Some(3.0));
        assert_eq!(mean(&[]), None);
    }

    #[test]
    fn median_odd_and_even() {
        assert_eq!(median(&[5.0, 1.0, 3.0]), Some(3.0));
        assert_eq!(median(&[4.0, 1.0, 3.0, 2.0]), Some(2.5));
        assert_eq!(median(&[]), None);
    }

    #[test]
    fn moving_average_windows() {
        assert_eq!(moving_average(&[1.0, 2.0, 3.0, 4.0], 2), vec![1.5, 2.5, 3.5]);
        assert_eq!(moving_average(&[1.0, 2.0], 3), Vec::<f64>::new());
        assert_eq!(moving_average(&[2.0, 4.0, 6.0], 3), vec![4.0]);
    }

    #[test]
    fn histogram_clamps_outliers() {
        assert_eq!(histogram(&[0.0, 1.0, 2.5, 9.9, 10.0, -3.0], 0.0, 10.0, 5), vec![3, 1, 0, 0, 2]);
        assert_eq!(histogram(&[1.0], 0.0, 0.0, 3), vec![0, 0, 0]);
    }
}
''', [("    if v.len() % 2 == 0 {\n        Some((v[mid - 1] + v[mid]) / 2.0)\n    } else {\n        Some(v[mid])\n    }",
       "    Some(v[mid])")]),

    "calendar": ('''/// Gregorian leap years: every fourth year, but not centuries unless divisible by 400.
pub fn is_leap_year(year: i32) -> bool {
    (year % 4 == 0 && year % 100 != 0) || year % 400 == 0
}

/// Days in a month (1-12) of a year, None for a month out of range.
pub fn days_in_month(year: i32, month: u32) -> Option<u32> {
    match month {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => Some(31),
        4 | 6 | 9 | 11 => Some(30),
        2 => {
            if is_leap_year(year) {
                Some(29)
            } else {
                Some(28)
            }
        }
        _ => None,
    }
}

/// The day's number in its year (1 January is 1), None for a date that does not exist.
pub fn day_of_year(year: i32, month: u32, day: u32) -> Option<u32> {
    let last = days_in_month(year, month)?;
    if day == 0 || day > last {
        return None;
    }
    let mut total = day;
    for m in 1..month {
        total += days_in_month(year, m)?;
    }
    Some(total)
}

/// The weekday of a date, 0 = Monday ... 6 = Sunday (Zeller's congruence).
pub fn weekday(year: i32, month: u32, day: u32) -> u32 {
    let (y, m) = if month < 3 { (year - 1, month + 12) } else { (year, month) };
    let k = y % 100;
    let j = y / 100;
    let h = (day as i32 + (13 * (m as i32 + 1)) / 5 + k + k / 4 + j / 4 + 5 * j) % 7;
    ((h + 5) % 7) as u32
}
''', '''#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn leap_years() {
        assert!(is_leap_year(2024));
        assert!(is_leap_year(2000));
        assert!(!is_leap_year(1900));
        assert!(!is_leap_year(2023));
    }

    #[test]
    fn month_lengths() {
        assert_eq!(days_in_month(2023, 2), Some(28));
        assert_eq!(days_in_month(2024, 2), Some(29));
        assert_eq!(days_in_month(2024, 4), Some(30));
        assert_eq!(days_in_month(2024, 13), None);
    }

    #[test]
    fn day_numbers() {
        assert_eq!(day_of_year(2023, 1, 1), Some(1));
        assert_eq!(day_of_year(2023, 3, 1), Some(60));
        assert_eq!(day_of_year(2024, 12, 31), Some(366));
        assert_eq!(day_of_year(2023, 2, 29), None);
    }

    #[test]
    fn weekdays() {
        assert_eq!(weekday(2024, 1, 1), 0);
        assert_eq!(weekday(2023, 12, 31), 6);
        assert_eq!(weekday(2000, 2, 29), 1);
    }
}
''', [("    (year % 4 == 0 && year % 100 != 0) || year % 400 == 0", "    year % 4 == 0"),
      ("    if day == 0 || day > last {", "    if day > last {")]),

    "duration": ('''/// Seconds in a duration like "1h30m", "45s" or "2h5s"; None for anything else.
pub fn parse_duration(s: &str) -> Option<u64> {
    let mut total = 0;
    let mut digits = String::new();
    for c in s.trim().chars() {
        if c.is_ascii_digit() {
            digits.push(c);
            continue;
        }
        if digits.is_empty() {
            return None;
        }
        let n: u64 = digits.parse().ok()?;
        let unit = match c {
            'h' => 3600,
            'm' => 60,
            's' => 1,
            _ => return None,
        };
        total += n * unit;
        digits.clear();
    }
    if !digits.is_empty() || total == 0 {
        return None;
    }
    Some(total)
}

/// "H:MM:SS" for an hour or more, else "M:SS".
pub fn format_duration(secs: u64) -> String {
    let h = secs / 3600;
    let m = (secs % 3600) / 60;
    let s = secs % 60;
    if h > 0 {
        format!("{}:{:02}:{:02}", h, m, s)
    } else {
        format!("{}:{:02}", m, s)
    }
}
''', '''#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_units() {
        assert_eq!(parse_duration("1h30m"), Some(5400));
        assert_eq!(parse_duration("45s"), Some(45));
        assert_eq!(parse_duration(" 2h5s "), Some(7205));
    }

    #[test]
    fn rejects_bad_durations() {
        assert_eq!(parse_duration("90"), None);
        assert_eq!(parse_duration("h"), None);
        assert_eq!(parse_duration("3d"), None);
        assert_eq!(parse_duration(""), None);
    }

    #[test]
    fn formats() {
        assert_eq!(format_duration(65), "1:05");
        assert_eq!(format_duration(3725), "1:02:05");
        assert_eq!(format_duration(0), "0:00");
    }
}
''', [("    if !digits.is_empty() || total == 0 {", "    if total == 0 {")]),

    "ranges": ('''/// Inclusive ranges merged where they overlap or touch, sorted by start.
pub fn merge(mut ranges: Vec<(i64, i64)>) -> Vec<(i64, i64)> {
    ranges.sort();
    let mut out: Vec<(i64, i64)> = Vec::new();
    for (lo, hi) in ranges {
        if let Some(last) = out.last_mut() {
            if lo <= last.1 + 1 {
                last.1 = last.1.max(hi);
                continue;
            }
        }
        out.push((lo, hi));
    }
    out
}

/// Page numbers in a spec like "1-3,7,9-10"; None when a part is not a number or a range runs backwards.
pub fn parse_pages(spec: &str) -> Option<Vec<u32>> {
    let mut pages = Vec::new();
    for part in spec.split(',') {
        let part = part.trim();
        if let Some((a, b)) = part.split_once('-') {
            let lo: u32 = a.trim().parse().ok()?;
            let hi: u32 = b.trim().parse().ok()?;
            if lo > hi {
                return None;
            }
            pages.extend(lo..=hi);
        } else {
            pages.push(part.parse().ok()?);
        }
    }
    pages.sort_unstable();
    pages.dedup();
    Some(pages)
}

/// The total count of integers the ranges cover, overlaps counted once.
pub fn covered(ranges: &[(i64, i64)]) -> i64 {
    merge(ranges.to_vec()).iter().map(|(lo, hi)| hi - lo + 1).sum()
}
''', '''#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn merges_overlapping_and_touching() {
        assert_eq!(merge(vec![(6, 8), (1, 3), (2, 4)]), vec![(1, 4), (6, 8)]);
        assert_eq!(merge(vec![(1, 2), (4, 5)]), vec![(1, 2), (4, 5)]);
        assert_eq!(merge(vec![(1, 10), (2, 3)]), vec![(1, 10)]);
    }

    #[test]
    fn parses_page_specs() {
        assert_eq!(parse_pages("1-3,7, 9-10"), Some(vec![1, 2, 3, 7, 9, 10]));
        assert_eq!(parse_pages("4,2,2"), Some(vec![2, 4]));
        assert_eq!(parse_pages("5-3"), None);
        assert_eq!(parse_pages("x"), None);
    }

    #[test]
    fn counts_coverage() {
        assert_eq!(covered(&[(1, 3), (2, 5), (10, 10)]), 6);
        assert_eq!(covered(&[]), 0);
    }
}
''', [("            if lo <= last.1 + 1 {\n                last.1 = last.1.max(hi);",
       "            if lo < last.1 {\n                last.1 = hi;"),
      ("    pages.sort_unstable();\n    pages.dedup();\n", "")]),

    "inventory": ('''use std::collections::BTreeMap;

#[derive(Debug, Clone, PartialEq)]
pub struct Item {
    pub qty: u32,
    pub price_cents: u64,
}

/// Stock by item name.
#[derive(Debug, Default)]
pub struct Inventory {
    items: BTreeMap<String, Item>,
}

impl Inventory {
    pub fn new() -> Self {
        Self::default()
    }

    /// Adds stock; a known item keeps its count and takes the new price.
    pub fn add(&mut self, name: &str, qty: u32, price_cents: u64) {
        let item = self.items.entry(name.to_string()).or_insert(Item { qty: 0, price_cents });
        item.qty += qty;
        item.price_cents = price_cents;
    }

    /// Takes `qty` out of stock; an item that reaches zero is gone. Errors leave the stock unchanged.
    pub fn remove(&mut self, name: &str, qty: u32) -> Result<(), String> {
        let item = self.items.get_mut(name).ok_or_else(|| format!("no item {name}"))?;
        if item.qty < qty {
            return Err(format!("only {} of {name}", item.qty));
        }
        item.qty -= qty;
        if item.qty == 0 {
            self.items.remove(name);
        }
        Ok(())
    }

    pub fn quantity(&self, name: &str) -> u32 {
        self.items.get(name).map_or(0, |i| i.qty)
    }

    /// The stock's worth in cents.
    pub fn total_value(&self) -> u64 {
        let mut total = 0;
        for item in self.items.values() {
            total += item.qty as u64 * item.price_cents;
        }
        total
    }

    /// Names with at most `threshold` left, fewest first (ties by name).
    pub fn low_stock(&self, threshold: u32) -> Vec<String> {
        let mut low: Vec<(&String, u32)> =
            self.items.iter().filter(|(_, i)| i.qty <= threshold).map(|(n, i)| (n, i.qty)).collect();
        low.sort_by(|a, b| a.1.cmp(&b.1).then(a.0.cmp(b.0)));
        low.into_iter().map(|(n, _)| n.clone()).collect()
    }

    /// The most valuable line (quantity times price), None for an empty stock.
    pub fn top_item(&self) -> Option<String> {
        let mut best: Option<(&String, u64)> = None;
        for (name, item) in &self.items {
            let value = item.qty as u64 * item.price_cents;
            if best.map_or(true, |(_, v)| value > v) {
                best = Some((name, value));
            }
        }
        best.map(|(n, _)| n.clone())
    }
}
''', "", [("        if item.qty < qty {", "        if item.qty <= qty {"),
          ("        if item.qty == 0 {\n            self.items.remove(name);\n        }\n", ""),
          ("i.qty <= threshold", "i.qty < threshold")]),
}

INVENTORY_TESTS = """use tally::inventory::Inventory;

fn shop() -> Inventory {
    let mut inv = Inventory::new();
    inv.add("apple", 10, 30);
    inv.add("pear", 2, 50);
    inv.add("plum", 5, 20);
    inv
}

#[test]
fn add_accumulates_and_reprices() {
    let mut inv = shop();
    inv.add("apple", 5, 40);
    assert_eq!(inv.quantity("apple"), 15);
    assert_eq!(inv.total_value(), 15 * 40 + 2 * 50 + 5 * 20);
}

#[test]
fn remove_checks_stock() {
    let mut inv = shop();
    assert!(inv.remove("pear", 3).is_err());
    assert_eq!(inv.quantity("pear"), 2);
    assert!(inv.remove("kiwi", 1).is_err());
    inv.remove("pear", 2).unwrap();
    assert_eq!(inv.quantity("pear"), 0);
    assert_eq!(inv.low_stock(0), Vec::<String>::new());
}

#[test]
fn remove_exactly_what_is_left() {
    let mut inv = shop();
    assert!(inv.remove("plum", 5).is_ok());
    assert_eq!(inv.total_value(), 10 * 30 + 2 * 50);
}

#[test]
fn low_stock_sorted() {
    let inv = shop();
    assert_eq!(inv.low_stock(5), vec!["pear".to_string(), "plum".to_string()]);
    assert_eq!(inv.low_stock(1), Vec::<String>::new());
}

#[test]
fn top_item_by_value() {
    let inv = shop();
    assert_eq!(inv.top_item(), Some("apple".to_string()));
    assert_eq!(Inventory::new().top_item(), None);
}
"""


def _early(code: str, fixes: list[tuple[str, str]]) -> str:
    for fixed, first in fixes:
        assert fixed in code, fixed
        code = code.replace(fixed, first, 1)
    return code


def create(repo: Path) -> None:
    repo.mkdir(parents=True, exist_ok=False)

    def git(*args: str) -> None:
        subprocess.run(["git", "-c", "user.name=Sample", "-c", "user.email=sample@example.invalid",
                        "-c", "commit.gpgsign=false", *args], cwd=repo, check=True)

    git("init", "-q")
    (repo / "src").mkdir()
    (repo / "Cargo.toml").write_text(CARGO)
    (repo / ".gitignore").write_text("/target\n")
    (repo / "src" / "lib.rs").write_text(LIB)
    for name, (code, _, fixes) in MODULES.items():
        (repo / "src" / f"{name}.rs").write_text(_early(code, fixes))
    git("add", ".")
    git("commit", "-qm", "First versions of the back-office helpers")
    for name, (code, tests, _) in MODULES.items():
        (repo / "src" / f"{name}.rs").write_text(code + ("\n" + tests if tests else ""))
        if name == "inventory":
            (repo / "tests").mkdir()
            (repo / "tests" / "inventory.rs").write_text(INVENTORY_TESTS)
        git("add", ".")
        git("commit", "-qm", f"Fix {name} edge cases and cover them with tests")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    create(parser.parse_args().destination)


if __name__ == "__main__":
    main()
