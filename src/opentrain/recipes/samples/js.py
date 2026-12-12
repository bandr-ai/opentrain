"""A small TypeScript library with vitest tests, built as a git history: modules added with first versions
that miss an edge case each, then one small commit per fix that adds the test it needed.

Level 1 (generated bugs) has about 25 functions with real logic to break; level 2 (a real commit undone)
has the fix commits, each one function and its test.
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

HERE = Path(__file__).parent

PACKAGE = """{
  "name": "tally-utils",
  "version": "0.3.0",
  "private": true,
  "type": "module",
  "scripts": {
    "test": "vitest run"
  },
  "devDependencies": {
    "vitest": "3.2.4"
  }
}
"""

TSCONFIG = """{
  "compilerOptions": {
    "target": "ES2022",
    "module": "ESNext",
    "moduleResolution": "Bundler",
    "strict": true,
    "noEmit": true
  },
  "include": ["src", "test"]
}
"""

MONEY = r'''export type Currency = "USD" | "EUR" | "JPY";

const DECIMALS: Record<Currency, number> = { USD: 2, EUR: 2, JPY: 0 };
const SYMBOLS: Record<Currency, string> = { USD: "$", EUR: "€", JPY: "¥" };

/** Parse "12.34", "$1,200.5" or "-3" into integer cents. Throws on anything else. */
export function parseAmount(input: string): number {
  const cleaned = input.trim().replace(/[$€,\s]/g, "");
  const match = /^(-)?(\d+)(?:\.(\d{1,2}))?$/.exec(cleaned);
  if (match === null) {
    throw new Error(`not an amount: ${input}`);
  }
  const whole = Number(match[2]);
  const fraction = match[3] === undefined ? 0 : Number(match[3].padEnd(2, "0"));
  const cents = whole * 100 + fraction;
  return match[1] ? -cents : cents;
}

/** Format an amount in minor units ("cents") with its symbol and thousands separators. */
export function formatMoney(minor: number, currency: Currency = "USD"): string {
  const decimals = DECIMALS[currency];
  const negative = minor < 0;
  const abs = Math.abs(minor);
  const unit = 10 ** decimals;
  const whole = Math.floor(abs / unit);
  const fraction = abs % unit;
  const grouped = String(whole).replace(/\B(?=(\d{3})+(?!\d))/g, ",");
  let text = grouped;
  if (decimals > 0) {
    text = `${grouped}.${String(fraction).padStart(decimals, "0")}`;
  }
  text = `${SYMBOLS[currency]}${text}`;
  return negative ? `-${text}` : text;
}

/** Split a total into parts that differ by at most one cent and add up to the total. */
export function splitEvenly(total: number, parts: number): number[] {
  if (!Number.isInteger(parts) || parts <= 0) {
    throw new RangeError("parts must be a positive integer");
  }
  const base = Math.floor(total / parts);
  const remainder = total - base * parts;
  const shares: number[] = [];
  for (let i = 0; i < parts; i++) {
    shares.push(i < remainder ? base + 1 : base);
  }
  return shares;
}

/** Take a percentage off, rounded to the nearest cent, never below zero. */
export function applyDiscount(cents: number, percent: number): number {
  if (percent < 0 || percent > 100) {
    throw new RangeError("percent must be between 0 and 100");
  }
  const off = Math.round((cents * percent) / 100);
  return Math.max(0, cents - off);
}
'''

MONEY_TEST = r'''import { describe, expect, it } from "vitest";
import { applyDiscount, formatMoney, parseAmount, splitEvenly } from "../src/money";

describe("parseAmount", () => {
  it("reads plain and decorated amounts", () => {
    expect(parseAmount("12.34")).toBe(1234);
    expect(parseAmount(" $1,200.00 ")).toBe(120000);
    expect(parseAmount("7")).toBe(700);
  });

  it("reads negative amounts", () => {
    expect(parseAmount("-3.25")).toBe(-325);
  });

  it("rejects text that is not an amount", () => {
    expect(() => parseAmount("12.345")).toThrow("not an amount");
    expect(() => parseAmount("abc")).toThrow();
  });

  it("reads a one-digit fraction as tenths", () => {
    expect(parseAmount("1.5")).toBe(150);
    expect(parseAmount("€0.1")).toBe(10);
  });
});

describe("formatMoney", () => {
  it("groups thousands", () => {
    expect(formatMoney(123456789)).toBe("$1,234,567.89");
    expect(formatMoney(99)).toBe("$0.99");
  });

  it("formats currencies without minor units", () => {
    expect(formatMoney(1500, "JPY")).toBe("¥1,500");
  });

  it("puts the sign before the symbol", () => {
    expect(formatMoney(-2550, "EUR")).toBe("-€25.50");
  });

  it("pads the cents", () => {
    expect(formatMoney(105)).toBe("$1.05");
    expect(formatMoney(100000)).toBe("$1,000.00");
  });
});

describe("splitEvenly", () => {
  it("splits an even total", () => {
    expect(splitEvenly(900, 3)).toEqual([300, 300, 300]);
  });

  it("rejects a bad number of parts", () => {
    expect(() => splitEvenly(100, 0)).toThrow(RangeError);
    expect(() => splitEvenly(100, 1.5)).toThrow(RangeError);
  });

  it("hands the leftover cents to the first parts", () => {
    expect(splitEvenly(1000, 3)).toEqual([334, 333, 333]);
    expect(splitEvenly(5, 4)).toEqual([2, 1, 1, 1]);
  });
});

describe("applyDiscount", () => {
  it("takes a percentage off", () => {
    expect(applyDiscount(2000, 15)).toBe(1700);
    expect(applyDiscount(999, 50)).toBe(499);
  });

  it("allows the whole range and nothing outside it", () => {
    expect(applyDiscount(1234, 0)).toBe(1234);
    expect(applyDiscount(1234, 100)).toBe(0);
    expect(() => applyDiscount(100, 101)).toThrow(RangeError);
    expect(() => applyDiscount(100, -1)).toThrow(RangeError);
  });
});
'''

TEXT = r'''/** A URL slug: lowercase ASCII words joined by dashes. */
export function slugify(title: string): string {
  return title
    .normalize("NFKD")
    .replace(/[̀-ͯ]/g, "")
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, "-")
    .replace(/^-+|-+$/g, "");
}

/** Shorten text to at most max characters, cutting at a word boundary when one is near. */
export function truncate(text: string, max: number, ellipsis = "..."): string {
  if (text.length <= max) {
    return text;
  }
  if (max <= ellipsis.length) {
    return ellipsis.slice(0, max);
  }
  const cut = text.slice(0, max - ellipsis.length);
  const space = cut.lastIndexOf(" ");
  const head = space > cut.length / 2 ? cut.slice(0, space) : cut;
  return head.trimEnd() + ellipsis;
}

const SMALL_WORDS = new Set(["a", "an", "and", "of", "the", "in", "on", "to", "for"]);

/** Capitalise each word except short joining words after the first. */
export function titleCase(text: string): string {
  const words = text.split(/\s+/).filter((word) => word.length > 0);
  const out: string[] = [];
  for (let i = 0; i < words.length; i++) {
    const lower = words[i].toLowerCase();
    if (i > 0 && SMALL_WORDS.has(lower)) {
      out.push(lower);
    } else {
      out.push(lower[0].toUpperCase() + lower.slice(1));
    }
  }
  return out.join(" ");
}

/** Break text into lines of at most width characters (a longer word gets a line of its own). */
export function wrapText(text: string, width: number): string[] {
  const lines: string[] = [];
  let line = "";
  for (const word of text.split(/\s+/)) {
    if (word === "") {
      continue;
    }
    if (line === "") {
      line = word;
    } else if (line.length + 1 + word.length <= width) {
      line = `${line} ${word}`;
    } else {
      lines.push(line);
      line = word;
    }
  }
  if (line !== "") {
    lines.push(line);
  }
  return lines;
}

/** Initials of a person's name, at most three letters. */
export function initials(name: string): string {
  const parts = name.trim().split(/[\s-]+/).filter((p) => p.length > 0);
  let out = "";
  for (const part of parts) {
    if (out.length >= 3) {
      break;
    }
    out += part[0].toUpperCase();
  }
  return out;
}
'''

TEXT_TEST = r'''import { describe, expect, it } from "vitest";
import { initials, slugify, titleCase, truncate, wrapText } from "../src/text";

describe("slugify", () => {
  it("joins lowercase words with dashes", () => {
    expect(slugify("Hello World")).toBe("hello-world");
    expect(slugify("Crème brûlée recipes")).toBe("creme-brulee-recipes");
  });

  it("drops dashes at the ends", () => {
    expect(slugify("  --Top 10 tips!-- ")).toBe("top-10-tips");
    expect(slugify("?why")).toBe("why");
  });
});

describe("truncate", () => {
  it("keeps short text", () => {
    expect(truncate("short", 10)).toBe("short");
    expect(truncate("exactly10!", 10)).toBe("exactly10!");
  });

  it("cuts at a word boundary", () => {
    expect(truncate("the quick brown fox jumps", 16)).toBe("the quick...");
  });

  it("cuts inside a long word", () => {
    expect(truncate("abcdefghijklmnop", 8)).toBe("abcde...");
    expect(truncate("abcdef", 2)).toBe("..");
  });
});

describe("titleCase", () => {
  it("capitalises words", () => {
    expect(titleCase("lord of the rings")).toBe("Lord of the Rings");
    expect(titleCase("  SHOUTING   text ")).toBe("Shouting Text");
  });

  it("capitalises a small word at the start", () => {
    expect(titleCase("a tale for two")).toBe("A Tale for Two");
  });
});

describe("wrapText", () => {
  it("wraps words into lines", () => {
    expect(wrapText("one two three four five", 12)).toEqual(["one two", "three four", "five"]);
  });

  it("gives a long word its own line", () => {
    expect(wrapText("a extraordinarily b", 5)).toEqual(["a", "extraordinarily", "b"]);
    expect(wrapText("   ", 5)).toEqual([]);
  });

  it("fills a line up to the width exactly", () => {
    expect(wrapText("ab cd ef", 5)).toEqual(["ab cd", "ef"]);
  });
});

describe("initials", () => {
  it("takes the first letter of each name", () => {
    expect(initials("ada lovelace")).toBe("AL");
    expect(initials("Jean-Luc Picard")).toBe("JLP");
  });

  it("stops at three letters", () => {
    expect(initials("a b c d e")).toBe("ABC");
    expect(initials("   ")).toBe("");
  });
});
'''

DATES = r'''export interface DateParts {
  year: number;
  month: number;
  day: number;
}

export function isLeapYear(year: number): boolean {
  return (year % 4 === 0 && year % 100 !== 0) || year % 400 === 0;
}

export function daysInMonth(year: number, month: number): number {
  if (month < 1 || month > 12) {
    throw new RangeError(`month out of range: ${month}`);
  }
  if (month === 2) {
    return isLeapYear(year) ? 29 : 28;
  }
  return [4, 6, 9, 11].includes(month) ? 30 : 31;
}

/** Read an ISO calendar date (YYYY-MM-DD), checking the day exists. */
export function parseDate(iso: string): DateParts {
  const match = /^(\d{4})-(\d{2})-(\d{2})$/.exec(iso);
  if (!match) {
    throw new Error(`not a date: ${iso}`);
  }
  const year = Number(match[1]);
  const month = Number(match[2]);
  const day = Number(match[3]);
  if (day < 1 || day > daysInMonth(year, month)) {
    throw new RangeError(`no such day: ${iso}`);
  }
  return { year, month, day };
}

export function addDays(iso: string, days: number): string {
  const { year, month, day } = parseDate(iso);
  const date = new Date(Date.UTC(year, month - 1, day));
  date.setUTCDate(date.getUTCDate() + days);
  return date.toISOString().slice(0, 10);
}

/** Weekdays from start (inclusive) to end (exclusive). */
export function businessDaysBetween(start: string, end: string): number {
  let count = 0;
  let current = start;
  while (current < end) {
    const { year, month, day } = parseDate(current);
    const weekday = new Date(Date.UTC(year, month - 1, day)).getUTCDay();
    if (weekday !== 0 && weekday !== 6) {
      count += 1;
    }
    current = addDays(current, 1);
  }
  return count;
}

/** "1h 2m 5s", leaving out zero parts (but never everything). */
export function formatDuration(totalSeconds: number): string {
  if (totalSeconds < 0) {
    throw new RangeError("negative duration");
  }
  const hours = Math.floor(totalSeconds / 3600);
  const minutes = Math.floor((totalSeconds % 3600) / 60);
  const seconds = totalSeconds % 60;
  const parts: string[] = [];
  if (hours > 0) {
    parts.push(`${hours}h`);
  }
  if (minutes > 0) {
    parts.push(`${minutes}m`);
  }
  if (seconds > 0 || parts.length === 0) {
    parts.push(`${seconds}s`);
  }
  return parts.join(" ");
}
'''

DATES_TEST = r'''import { describe, expect, it } from "vitest";
import { addDays, businessDaysBetween, daysInMonth, formatDuration, isLeapYear, parseDate } from "../src/dates";

describe("isLeapYear", () => {
  it("knows ordinary leap years", () => {
    expect(isLeapYear(2024)).toBe(true);
    expect(isLeapYear(2023)).toBe(false);
  });

  it("applies the century rule", () => {
    expect(isLeapYear(1900)).toBe(false);
    expect(isLeapYear(2000)).toBe(true);
  });
});

describe("daysInMonth", () => {
  it("knows month lengths", () => {
    expect(daysInMonth(2023, 1)).toBe(31);
    expect(daysInMonth(2023, 4)).toBe(30);
    expect(daysInMonth(2023, 12)).toBe(31);
  });

  it("knows February", () => {
    expect(daysInMonth(2024, 2)).toBe(29);
    expect(daysInMonth(2023, 2)).toBe(28);
  });

  it("rejects a month out of range", () => {
    expect(() => daysInMonth(2023, 0)).toThrow(RangeError);
    expect(() => daysInMonth(2023, 13)).toThrow(RangeError);
  });
});

describe("parseDate", () => {
  it("reads a date", () => {
    expect(parseDate("2024-02-29")).toEqual({ year: 2024, month: 2, day: 29 });
  });

  it("rejects days that do not exist", () => {
    expect(() => parseDate("2023-02-29")).toThrow("no such day");
    expect(() => parseDate("2023-04-00")).toThrow("no such day");
    expect(() => parseDate("2023-4-1")).toThrow("not a date");
  });
});

describe("addDays", () => {
  it("moves across month and year ends", () => {
    expect(addDays("2023-01-31", 1)).toBe("2023-02-01");
    expect(addDays("2023-12-30", 3)).toBe("2024-01-02");
  });

  it("moves backwards", () => {
    expect(addDays("2024-03-01", -1)).toBe("2024-02-29");
  });
});

describe("businessDaysBetween", () => {
  it("skips weekends", () => {
    expect(businessDaysBetween("2024-06-03", "2024-06-09")).toBe(5);
    expect(businessDaysBetween("2024-06-08", "2024-06-09")).toBe(0);
  });

  it("does not count the end day", () => {
    expect(businessDaysBetween("2024-06-03", "2024-06-04")).toBe(1);
    expect(businessDaysBetween("2024-06-05", "2024-06-05")).toBe(0);
  });
});

describe("formatDuration", () => {
  it("shows the parts that are not zero", () => {
    expect(formatDuration(3725)).toBe("1h 2m 5s");
    expect(formatDuration(3600)).toBe("1h");
    expect(formatDuration(61)).toBe("1m 1s");
  });

  it("shows zero seconds for nothing", () => {
    expect(formatDuration(0)).toBe("0s");
    expect(() => formatDuration(-1)).toThrow(RangeError);
  });
});
'''

VALIDATE = r'''/** A plausible address: one @, something before it, a dotted domain with a top level of two or more letters. */
export function isValidEmail(value: string): boolean {
  const at = value.indexOf("@");
  if (at <= 0 || at !== value.lastIndexOf("@")) {
    return false;
  }
  const domain = value.slice(at + 1);
  const dot = domain.lastIndexOf(".");
  return dot > 0 && dot < domain.length - 2 && !/\s/.test(value);
}

/** What a password still needs, in a fixed order; empty when it is good enough. */
export function passwordProblems(password: string): string[] {
  const problems: string[] = [];
  if (password.length < 10) {
    problems.push("at least 10 characters");
  }
  if (!/[A-Z]/.test(password)) {
    problems.push("an uppercase letter");
  }
  if (!/[a-z]/.test(password)) {
    problems.push("a lowercase letter");
  }
  if (!/\d/.test(password)) {
    problems.push("a digit");
  }
  if (/(.)\1\1/.test(password)) {
    problems.push("no character three times in a row");
  }
  return problems;
}

/** The Luhn checksum of a card number (spaces and dashes allowed). */
export function luhnValid(cardNumber: string): boolean {
  const digits = cardNumber.replace(/[\s-]/g, "");
  if (!/^\d{12,19}$/.test(digits)) {
    return false;
  }
  let sum = 0;
  for (let i = 0; i < digits.length; i++) {
    let d = Number(digits[digits.length - 1 - i]);
    if (i % 2 === 1) {
      d *= 2;
      if (d > 9) {
        d -= 9;
      }
    }
    sum += d;
  }
  return sum % 10 === 0;
}

/** A North American number in E.164 form ("+15551234567"), or null. */
export function normalizePhone(input: string): string | null {
  const digits = input.replace(/\D/g, "");
  if (digits.length === 11 && digits.startsWith("1")) {
    return `+${digits}`;
  }
  if (digits.length === 10) {
    return `+1${digits}`;
  }
  return null;
}
'''

VALIDATE_TEST = r'''import { describe, expect, it } from "vitest";
import { isValidEmail, luhnValid, normalizePhone, passwordProblems } from "../src/validate";

describe("isValidEmail", () => {
  it("accepts ordinary addresses", () => {
    expect(isValidEmail("ada@example.com")).toBe(true);
    expect(isValidEmail("a.b+tag@mail.example.co")).toBe(true);
  });

  it("rejects malformed addresses", () => {
    expect(isValidEmail("@example.com")).toBe(false);
    expect(isValidEmail("a@@example.com")).toBe(false);
    expect(isValidEmail("a@example")).toBe(false);
    expect(isValidEmail("a@example.c")).toBe(false);
    expect(isValidEmail("a b@example.com")).toBe(false);
  });
});

describe("passwordProblems", () => {
  it("passes a strong password", () => {
    expect(passwordProblems("Correct7Horse")).toEqual([]);
  });

  it("lists what is missing in order", () => {
    expect(passwordProblems("short")).toEqual(["at least 10 characters", "an uppercase letter", "a digit"]);
    expect(passwordProblems("ALLCAPS12345")).toEqual(["a lowercase letter"]);
  });

  it("rejects runs of one character", () => {
    expect(passwordProblems("Goood1234567")).toEqual(["no character three times in a row"]);
  });
});

describe("luhnValid", () => {
  it("accepts valid numbers", () => {
    expect(luhnValid("4539 1488 0343 6467")).toBe(true);
    expect(luhnValid("79927398713")).toBe(false);
    expect(luhnValid("378282246310005")).toBe(true);
  });

  it("rejects a wrong check digit", () => {
    expect(luhnValid("4539-1488-0343-6468")).toBe(false);
  });

  it("rejects text and short numbers", () => {
    expect(luhnValid("4539 1488 abcd 6467")).toBe(false);
    expect(luhnValid("0")).toBe(false);
  });
});

describe("normalizePhone", () => {
  it("formats ten digits", () => {
    expect(normalizePhone("(555) 123-4567")).toBe("+15551234567");
  });

  it("keeps a leading country code", () => {
    expect(normalizePhone("1-555-123-4567")).toBe("+15551234567");
    expect(normalizePhone("25551234567")).toBeNull();
  });

  it("rejects other lengths", () => {
    expect(normalizePhone("123-4567")).toBeNull();
  });
});
'''

COLLECTIONS = r'''export function chunk<T>(items: T[], size: number): T[][] {
  if (size < 1) {
    throw new RangeError("size must be at least 1");
  }
  const out: T[][] = [];
  for (let i = 0; i < items.length; i += size) {
    out.push(items.slice(i, i + size));
  }
  return out;
}

export function groupBy<T, K>(items: T[], key: (item: T) => K): Map<K, T[]> {
  const groups = new Map<K, T[]>();
  for (const item of items) {
    const k = key(item);
    const bucket = groups.get(k);
    if (bucket === undefined) {
      groups.set(k, [item]);
    } else {
      bucket.push(item);
    }
  }
  return groups;
}

/** The first item for each key, in their original order. */
export function uniqueBy<T>(items: T[], key: (item: T) => unknown): T[] {
  const seen = new Set<unknown>();
  const out: T[] = [];
  for (const item of items) {
    const k = key(item);
    if (!seen.has(k)) {
      seen.add(k);
      out.push(item);
    }
  }
  return out;
}

/** The index of target in an ascending array, or -1. */
export function binarySearch(sorted: number[], target: number): number {
  let lo = 0;
  let hi = sorted.length - 1;
  while (lo <= hi) {
    const mid = Math.floor((lo + hi) / 2);
    if (sorted[mid] === target) {
      return mid;
    }
    if (sorted[mid] < target) {
      lo = mid + 1;
    } else {
      hi = mid - 1;
    }
  }
  return -1;
}

export function median(values: number[]): number {
  if (values.length === 0) {
    throw new RangeError("median of nothing");
  }
  const sorted = [...values].sort((a, b) => a - b);
  const mid = Math.floor(sorted.length / 2);
  return sorted.length % 2 === 1 ? sorted[mid] : (sorted[mid - 1] + sorted[mid]) / 2;
}

/** The mean of each full window of consecutive values. */
export function movingAverage(values: number[], window: number): number[] {
  if (window < 1 || window > values.length) {
    return [];
  }
  const out: number[] = [];
  let sum = 0;
  for (let i = 0; i < values.length; i++) {
    sum += values[i];
    if (i >= window) {
      sum -= values[i - window];
    }
    if (i >= window - 1) {
      out.push(sum / window);
    }
  }
  return out;
}
'''

COLLECTIONS_TEST = r'''import { describe, expect, it } from "vitest";
import { binarySearch, chunk, groupBy, median, movingAverage, uniqueBy } from "../src/collections";

describe("chunk", () => {
  it("splits into pieces of a size", () => {
    expect(chunk([1, 2, 3, 4, 5], 2)).toEqual([[1, 2], [3, 4], [5]]);
    expect(chunk([1, 2, 3], 3)).toEqual([[1, 2, 3]]);
    expect(chunk([], 4)).toEqual([]);
  });

  it("rejects a size below one", () => {
    expect(() => chunk([1], 0)).toThrow(RangeError);
  });
});

describe("groupBy", () => {
  it("groups items by key in order", () => {
    const groups = groupBy(["apple", "avocado", "banana", "blueberry", "cherry"], (s) => s[0]);
    expect([...groups.keys()]).toEqual(["a", "b", "c"]);
    expect(groups.get("b")).toEqual(["banana", "blueberry"]);
    expect(groups.get("c")).toEqual(["cherry"]);
  });
});

describe("uniqueBy", () => {
  it("keeps the first item for each key", () => {
    const people = [{ id: 1, n: "a" }, { id: 2, n: "b" }, { id: 1, n: "c" }];
    expect(uniqueBy(people, (p) => p.id).map((p) => p.n)).toEqual(["a", "b"]);
    expect(uniqueBy([3, 1, 3, 2, 1], (x) => x)).toEqual([3, 1, 2]);
  });
});

describe("binarySearch", () => {
  it("finds items", () => {
    const xs = [1, 3, 5, 7, 9, 11];
    expect(binarySearch(xs, 1)).toBe(0);
    expect(binarySearch(xs, 7)).toBe(3);
    expect(binarySearch(xs, 11)).toBe(5);
  });

  it("returns -1 for a missing item", () => {
    expect(binarySearch([1, 3, 5], 4)).toBe(-1);
    expect(binarySearch([], 4)).toBe(-1);
  });

  it("finds the only item", () => {
    expect(binarySearch([42], 42)).toBe(0);
  });
});

describe("median", () => {
  it("takes the middle of an odd count", () => {
    expect(median([5, 1, 3])).toBe(3);
  });

  it("averages the middle pair of an even count", () => {
    expect(median([4, 1, 3, 2])).toBe(2.5);
    expect(() => median([])).toThrow(RangeError);
  });

  it("sorts numbers by value", () => {
    expect(median([10, 9, 2])).toBe(9);
  });
});

describe("movingAverage", () => {
  it("averages each window", () => {
    expect(movingAverage([1, 2, 3, 4, 5], 3)).toEqual([2, 3, 4]);
    expect(movingAverage([2, 4], 1)).toEqual([2, 4]);
  });

  it("is empty for a window larger than the values", () => {
    expect(movingAverage([1, 2], 3)).toEqual([]);
  });

  it("is empty for a window below one", () => {
    expect(movingAverage([1, 2], 0)).toEqual([]);
    expect(movingAverage([1, 2], -1)).toEqual([]);
  });
});
'''

CSV = r'''/** The fields of one CSV line; quoted fields may hold the delimiter and doubled quotes. */
export function parseCsvLine(line: string, delimiter = ","): string[] {
  const fields: string[] = [];
  let field = "";
  let quoted = false;
  for (let i = 0; i < line.length; i++) {
    const ch = line[i];
    if (quoted) {
      if (ch === '"' && line[i + 1] === '"') {
        field += '"';
        i++;
      } else if (ch === '"') {
        quoted = false;
      } else {
        field += ch;
      }
    } else if (ch === '"' && field === "") {
      quoted = true;
    } else if (ch === delimiter) {
      fields.push(field);
      field = "";
    } else {
      field += ch;
    }
  }
  fields.push(field);
  return fields;
}

/** A query string as an object; a key given more than once collects its values in a list. */
export function parseQuery(query: string): Record<string, string | string[]> {
  const out: Record<string, string | string[]> = {};
  const body = query.startsWith("?") ? query.slice(1) : query;
  for (const pair of body.split("&")) {
    if (pair === "") {
      continue;
    }
    const eq = pair.indexOf("=");
    const rawKey = eq === -1 ? pair : pair.slice(0, eq);
    const rawValue = eq === -1 ? "" : pair.slice(eq + 1);
    const key = decodeURIComponent(rawKey.replace(/\+/g, " "));
    const value = decodeURIComponent(rawValue.replace(/\+/g, " "));
    const existing = out[key];
    if (existing === undefined) {
      out[key] = value;
    } else if (Array.isArray(existing)) {
      existing.push(value);
    } else {
      out[key] = [existing, value];
    }
  }
  return out;
}

/** Read "key=value" lines, skipping blanks and # comments; later keys win. */
export function parseEnv(text: string): Map<string, string> {
  const out = new Map<string, string>();
  for (const raw of text.split("\n")) {
    const line = raw.trim();
    if (line === "" || line.startsWith("#")) {
      continue;
    }
    const eq = line.indexOf("=");
    if (eq <= 0) {
      throw new Error(`bad line: ${raw}`);
    }
    let value = line.slice(eq + 1).trim();
    if (value.length >= 2 && value.startsWith('"') && value.endsWith('"')) {
      value = value.slice(1, -1);
    }
    out.set(line.slice(0, eq).trim(), value);
  }
  return out;
}
'''

CSV_TEST = r'''import { describe, expect, it } from "vitest";
import { parseCsvLine, parseEnv, parseQuery } from "../src/csv";

describe("parseCsvLine", () => {
  it("splits on the delimiter", () => {
    expect(parseCsvLine("a,b,,d")).toEqual(["a", "b", "", "d"]);
    expect(parseCsvLine("x;y", ";")).toEqual(["x", "y"]);
  });

  it("keeps delimiters inside quotes", () => {
    expect(parseCsvLine('"Smith, Jane",42')).toEqual(["Smith, Jane", "42"]);
  });

  it("unescapes doubled quotes", () => {
    expect(parseCsvLine('"say ""hi""",ok')).toEqual(['say "hi"', "ok"]);
  });
});

describe("parseQuery", () => {
  it("reads keys and values", () => {
    expect(parseQuery("?q=hello+world&page=2")).toEqual({ q: "hello world", page: "2" });
    expect(parseQuery("flag&x=%2Fpath")).toEqual({ flag: "", x: "/path" });
  });

  it("collects repeated keys", () => {
    expect(parseQuery("tag=a&tag=b&tag=c")).toEqual({ tag: ["a", "b", "c"] });
    expect(parseQuery("")).toEqual({});
  });
});

describe("parseEnv", () => {
  it("reads pairs and skips comments", () => {
    const env = parseEnv('# settings\nHOST = example.com\n\nNAME="My App"\nHOST=override\n');
    expect(env.get("HOST")).toBe("override");
    expect(env.get("NAME")).toBe("My App");
    expect(env.size).toBe(2);
  });

  it("rejects a line without a key", () => {
    expect(() => parseEnv("=value")).toThrow("bad line");
    expect(() => parseEnv("novalue")).toThrow("bad line");
  });
});
'''

FILES = {"src/money.ts": MONEY, "test/money.test.ts": MONEY_TEST, "src/text.ts": TEXT, "test/text.test.ts": TEXT_TEST,
         "src/dates.ts": DATES, "test/dates.test.ts": DATES_TEST, "src/validate.ts": VALIDATE,
         "test/validate.test.ts": VALIDATE_TEST, "src/collections.ts": COLLECTIONS,
         "test/collections.test.ts": COLLECTIONS_TEST, "src/csv.ts": CSV, "test/csv.test.ts": CSV_TEST}

ADDS = [  # (files, message): the modules as first written
    (["src/money.ts", "src/text.ts", "src/collections.ts"], "Add money, text and collection helpers"),
    (["src/dates.ts"], "Add calendar date helpers"),
    (["src/validate.ts"], "Add input validation for sign-up forms"),
    (["src/csv.ts"], "Add CSV, query string and env file parsing"),
]

# (source file, first version, fixed version, test that came with the fix, commit message)
FIXES = [
    ("src/money.ts", 'Number(match[3])', 'Number(match[3].padEnd(2, "0"))', '''
  it("reads a one-digit fraction as tenths", () => {
    expect(parseAmount("1.5")).toBe(150);
    expect(parseAmount("€0.1")).toBe(10);
  });
''', "Read a one-digit fraction as tenths in parseAmount"),
    ("src/collections.ts", "if (window > values.length) {", "if (window < 1 || window > values.length) {", '''
  it("is empty for a window below one", () => {
    expect(movingAverage([1, 2], 0)).toEqual([]);
    expect(movingAverage([1, 2], -1)).toEqual([]);
  });
''', "Return no averages for a window below one"),
    ("src/money.ts", "${String(fraction)}", '${String(fraction).padStart(decimals, "0")}', '''
  it("pads the cents", () => {
    expect(formatMoney(105)).toBe("$1.05");
    expect(formatMoney(100000)).toBe("$1,000.00");
  });
''', "Pad cents to two digits in formatMoney"),
    ("src/text.ts", '''    .replace(/[^a-z0-9]+/g, "-");
}''', '''    .replace(/[^a-z0-9]+/g, "-")
    .replace(/^-+|-+$/g, "");
}''', '''
  it("drops dashes at the ends", () => {
    expect(slugify("  --Top 10 tips!-- ")).toBe("top-10-tips");
    expect(slugify("?why")).toBe("why");
  });
''', "Trim leading and trailing dashes from slugs"),
    ("src/dates.ts", "return year % 4 === 0;", "return (year % 4 === 0 && year % 100 !== 0) || year % 400 === 0;", '''
  it("applies the century rule", () => {
    expect(isLeapYear(1900)).toBe(false);
    expect(isLeapYear(2000)).toBe(true);
  });
''', "Apply the century rule in isLeapYear"),
    ("src/money.ts", "shares.push(base);", "shares.push(i < remainder ? base + 1 : base);", '''
  it("hands the leftover cents to the first parts", () => {
    expect(splitEvenly(1000, 3)).toEqual([334, 333, 333]);
    expect(splitEvenly(5, 4)).toEqual([2, 1, 1, 1]);
  });
''', "Make splitEvenly parts add up to the total"),
    ("src/text.ts", "line.length + 1 + word.length < width", "line.length + 1 + word.length <= width", '''
  it("fills a line up to the width exactly", () => {
    expect(wrapText("ab cd ef", 5)).toEqual(["ab cd", "ef"]);
  });
''', "Let wrapText fill a line to the full width"),
    ("src/dates.ts", "while (current <= end) {", "while (current < end) {", '''
  it("does not count the end day", () => {
    expect(businessDaysBetween("2024-06-03", "2024-06-04")).toBe(1);
    expect(businessDaysBetween("2024-06-05", "2024-06-05")).toBe(0);
  });
''', "Count business days up to but not including the end date"),
    ("src/validate.ts", '''  const digits = input.replace(/\\D/g, "");
  if (digits.length === 10) {''', '''  const digits = input.replace(/\\D/g, "");
  if (digits.length === 11 && digits.startsWith("1")) {
    return `+${digits}`;
  }
  if (digits.length === 10) {''', '''
  it("keeps a leading country code", () => {
    expect(normalizePhone("1-555-123-4567")).toBe("+15551234567");
    expect(normalizePhone("25551234567")).toBeNull();
  });
''', "Accept phone numbers with a leading 1 in normalizePhone"),
    ("src/collections.ts", "[...values].sort();", "[...values].sort((a, b) => a - b);", '''
  it("sorts numbers by value", () => {
    expect(median([10, 9, 2])).toBe(9);
  });
''', "Sort numerically in median"),
    ("src/csv.ts", '''      if (ch === '"') {
        quoted = false;''', '''      if (ch === '"' && line[i + 1] === '"') {
        field += '"';
        i++;
      } else if (ch === '"') {
        quoted = false;''', '''
  it("unescapes doubled quotes", () => {
    expect(parseCsvLine('"say ""hi""",ok')).toEqual(['say "hi"', "ok"]);
  });
''', "Unescape doubled quotes in CSV fields"),
    ("src/text.ts", '''    if (SMALL_WORDS.has(lower)) {''', '''    if (i > 0 && SMALL_WORDS.has(lower)) {''', '''
  it("capitalises a small word at the start", () => {
    expect(titleCase("a tale for two")).toBe("A Tale for Two");
  });
''', "Capitalise the first word in titleCase even when it is small"),
]


def _test_of(src: str) -> str:
    return src.replace("src/", "test/").replace(".ts", ".test.ts")


def _first(files: dict[str, str]) -> dict[str, str]:
    """Every file as first written: each fix undone and the test it brought removed."""
    out = dict(files)
    for path, old, new, test, _ in FIXES:
        assert out[path].count(new) == 1 and out[_test_of(path)].count(test) == 1, (path, new)
        out[path] = out[path].replace(new, old)
        out[_test_of(path)] = out[_test_of(path)].replace(test, "")
    return out


def create(repo: Path) -> None:
    """Write the sample library at ``repo`` (a new folder) as a git history of about 17 commits."""
    repo.mkdir(parents=True, exist_ok=False)
    stamp = [1_700_000_000]

    def git(*args: str) -> None:
        stamp[0] += 3600
        env = {**os.environ, "GIT_AUTHOR_DATE": f"{stamp[0]} +0000", "GIT_COMMITTER_DATE": f"{stamp[0]} +0000"}
        subprocess.run(["git", "-c", "user.name=Sample", "-c", "user.email=sample@example.invalid",
                        "-c", "commit.gpgsign=false", *args], cwd=repo, check=True, env=env, capture_output=True)

    def put(path: str, body: str) -> None:
        (repo / path).parent.mkdir(parents=True, exist_ok=True)
        (repo / path).write_text(body)

    git("init", "-q", "-b", "main")
    first = _first(FILES)
    put("package.json", PACKAGE)
    put("package-lock.json", (HERE / "js-package-lock.json").read_text())
    put("tsconfig.json", TSCONFIG)
    put(".gitignore", "node_modules/\ncoverage/\n")
    put("README.md", "# tally-utils\n\nSmall helpers for money, dates, text and forms.\n\n    npm ci && npx vitest run\n")
    for files, message in ADDS:
        for f in files:
            put(f, first[f])
            put(_test_of(f), first[_test_of(f)])
        git("add", "-A")
        git("commit", "-qm", message)
    now = dict(first)
    for path, old, new, test, message in FIXES:
        t = _test_of(path)
        now[path] = now[path].replace(old, new, 1)
        now[t] = _with_test(now[t], FILES[t], test)
        put(path, now[path])
        put(t, now[t])
        git("add", "-A")
        git("commit", "-qm", message)
    assert all(now[f] == FILES[f] for f in FILES), [f for f in FILES if now[f] != FILES[f]]


def _with_test(current: str, final: str, test: str) -> str:
    """``current`` with ``test`` put back where it sits in ``final``: after the text that precedes it there."""
    i = final.index(test)
    before = final[:i]
    # the longest tail of the final text before the test that the current text also has, unique in it
    for n in range(min(len(before), 400), 0, -1):
        anchor = before[-n:]
        if current.count(anchor) == 1:
            j = current.index(anchor) + n
            return current[:j] + test + current[j:]
    raise ValueError("no place for the test")
