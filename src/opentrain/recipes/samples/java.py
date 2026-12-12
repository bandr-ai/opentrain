"""A small Maven library (JUnit 5 only) with a history: first versions, then fixes that came with their tests."""
from __future__ import annotations

import argparse
import subprocess
from pathlib import Path

POM = """<?xml version="1.0" encoding="UTF-8"?>
<project xmlns="http://maven.apache.org/POM/4.0.0"
         xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance"
         xsi:schemaLocation="http://maven.apache.org/POM/4.0.0 https://maven.apache.org/xsd/maven-4.0.0.xsd">
  <modelVersion>4.0.0</modelVersion>
  <groupId>com.example</groupId>
  <artifactId>shelf</artifactId>
  <version>0.1.0</version>
  <packaging>jar</packaging>

  <properties>
    <maven.compiler.release>17</maven.compiler.release>
    <project.build.sourceEncoding>UTF-8</project.build.sourceEncoding>
  </properties>

  <dependencies>
    <dependency>
      <groupId>org.junit.jupiter</groupId>
      <artifactId>junit-jupiter</artifactId>
      <version>5.10.2</version>
      <scope>test</scope>
    </dependency>
  </dependencies>

  <build>
    <plugins>
      <plugin>
        <groupId>org.apache.maven.plugins</groupId>
        <artifactId>maven-surefire-plugin</artifactId>
        <version>3.2.5</version>
      </plugin>
    </plugins>
  </build>
</project>
"""

PKG = "com/example/shelf"

# class -> (code, test class, [(fixed, first version)]): the first commit has the first versions
CLASSES: dict[str, tuple[str, str, list[tuple[str, str]]]] = {
    "Text": ('''package com.example.shelf;

import java.util.ArrayList;
import java.util.List;

/** Text helpers for titles and labels. */
public final class Text {
    private Text() {}

    /** Lowercase words joined by single dashes; anything not a letter or digit separates words. */
    public static String slugify(String s) {
        StringBuilder out = new StringBuilder();
        boolean pending = false;
        for (char c : s.toCharArray()) {
            if (Character.isLetterOrDigit(c)) {
                if (pending && out.length() > 0) {
                    out.append('-');
                }
                out.append(Character.toLowerCase(c));
                pending = false;
            } else {
                pending = true;
            }
        }
        return out.toString();
    }

    /** At most {@code max} characters; a cut string ends in "..." within the limit. */
    public static String truncate(String s, int max) {
        if (s.length() <= max) {
            return s;
        }
        if (max < 3) {
            return s.substring(0, max);
        }
        return s.substring(0, max - 3) + "...";
    }

    /** Greedy word wrap: lines no longer than {@code width} unless a single word is. */
    public static List<String> wrap(String s, int width) {
        List<String> lines = new ArrayList<>();
        StringBuilder line = new StringBuilder();
        for (String word : s.trim().split("\\\\s+")) {
            if (word.isEmpty()) {
                continue;
            }
            if (line.length() > 0 && line.length() + 1 + word.length() > width) {
                lines.add(line.toString());
                line.setLength(0);
            }
            if (line.length() > 0) {
                line.append(' ');
            }
            line.append(word);
        }
        if (line.length() > 0) {
            lines.add(line.toString());
        }
        return lines;
    }

    /** Initials of the words, at most {@code max} of them, upper case. */
    public static String initials(String name, int max) {
        StringBuilder out = new StringBuilder();
        for (String word : name.trim().split("\\\\s+")) {
            if (!word.isEmpty() && out.length() < max) {
                out.append(Character.toUpperCase(word.charAt(0)));
            }
        }
        return out.toString();
    }
}
''', '''package com.example.shelf;

import static org.junit.jupiter.api.Assertions.assertEquals;

import java.util.List;
import org.junit.jupiter.api.Test;

class TextTest {
    @Test
    void slugifyCollapsesSeparators() {
        assertEquals("hello-world", Text.slugify("  Hello,  World! "));
        assertEquals("java-21-notes", Text.slugify("Java 21 Notes"));
        assertEquals("", Text.slugify("---"));
    }

    @Test
    void truncateKeepsShortStrings() {
        assertEquals("short", Text.truncate("short", 10));
        assertEquals("exact", Text.truncate("exact", 5));
    }

    @Test
    void truncateMarksCutStrings() {
        assertEquals("abcde...", Text.truncate("abcdefghij", 8));
        assertEquals("ab", Text.truncate("abcdef", 2));
    }

    @Test
    void wrapBreaksOnWidth() {
        assertEquals(List.of("the quick", "brown fox"), Text.wrap("the quick brown fox", 10));
        assertEquals(List.of("a bb", "ccc"), Text.wrap("a bb ccc", 4));
        assertEquals(List.of("unbreakable"), Text.wrap("unbreakable", 4));
        assertEquals(List.of(), Text.wrap("   ", 5));
    }

    @Test
    void initialsUpToMax() {
        assertEquals("ADL", Text.initials("ada  de lovelace", 3));
        assertEquals("AD", Text.initials("ada de lovelace", 2));
    }
}
''', [("                if (pending && out.length() > 0) {", "                if (pending) {"),
      ("        if (s.length() <= max) {", "        if (s.length() < max) {")]),

    "Stats": ('''package com.example.shelf;

import java.util.Arrays;

/** Numbers about loans: averages and spreads. */
public final class Stats {
    private Stats() {}

    /** The arithmetic mean, null for no values. */
    public static Double mean(double[] values) {
        if (values.length == 0) {
            return null;
        }
        double sum = 0;
        for (double v : values) {
            sum += v;
        }
        return sum / values.length;
    }

    /** The middle value; the mean of the two middle values for an even count; null for no values. */
    public static Double median(double[] values) {
        if (values.length == 0) {
            return null;
        }
        double[] v = values.clone();
        Arrays.sort(v);
        int mid = v.length / 2;
        if (v.length % 2 == 0) {
            return (v[mid - 1] + v[mid]) / 2;
        }
        return v[mid];
    }

    /** Means of each run of {@code window} consecutive values (none when there are fewer values). */
    public static double[] movingAverage(double[] values, int window) {
        if (window <= 0 || values.length < window) {
            return new double[0];
        }
        double[] out = new double[values.length - window + 1];
        double sum = 0;
        for (int i = 0; i < window; i++) {
            sum += values[i];
        }
        out[0] = sum / window;
        for (int i = window; i < values.length; i++) {
            sum += values[i] - values[i - window];
            out[i - window + 1] = sum / window;
        }
        return out;
    }

    /** The largest value minus the smallest, 0 for no values. */
    public static double range(double[] values) {
        if (values.length == 0) {
            return 0;
        }
        double lo = values[0];
        double hi = values[0];
        for (double v : values) {
            if (v < lo) {
                lo = v;
            }
            if (v > hi) {
                hi = v;
            }
        }
        return hi - lo;
    }
}
''', '''package com.example.shelf;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNull;

import org.junit.jupiter.api.Test;

class StatsTest {
    @Test
    void meanOfValues() {
        assertEquals(3.0, Stats.mean(new double[] {1, 2, 6}));
        assertNull(Stats.mean(new double[0]));
    }

    @Test
    void medianOddAndEven() {
        assertEquals(3.0, Stats.median(new double[] {5, 1, 3}));
        assertEquals(2.5, Stats.median(new double[] {4, 1, 3, 2}));
        assertNull(Stats.median(new double[0]));
    }

    @Test
    void movingAverageWindows() {
        assertArrayEquals(new double[] {1.5, 2.5, 3.5}, Stats.movingAverage(new double[] {1, 2, 3, 4}, 2));
        assertArrayEquals(new double[0], Stats.movingAverage(new double[] {1, 2}, 3));
        assertArrayEquals(new double[] {4}, Stats.movingAverage(new double[] {2, 4, 6}, 3));
    }

    @Test
    void rangeOfValues() {
        assertEquals(7.0, Stats.range(new double[] {3, -2, 5, 1}));
        assertEquals(0.0, Stats.range(new double[0]));
    }
}
''', [("        if (v.length % 2 == 0) {\n            return (v[mid - 1] + v[mid]) / 2;\n        }\n", ""),
      ("        double lo = values[0];", "        double lo = 0;")]),

    "Dates": ('''package com.example.shelf;

/** Calendar arithmetic for due dates, without java.time so the rules stay visible. */
public final class Dates {
    private Dates() {}

    /** Gregorian leap years: every fourth year, but not centuries unless divisible by 400. */
    public static boolean isLeapYear(int year) {
        return (year % 4 == 0 && year % 100 != 0) || year % 400 == 0;
    }

    /** Days in a month (1-12), -1 for a month out of range. */
    public static int daysInMonth(int year, int month) {
        switch (month) {
            case 4: case 6: case 9: case 11:
                return 30;
            case 2:
                return isLeapYear(year) ? 29 : 28;
            default:
                if (month < 1 || month > 12) {
                    return -1;
                }
                return 31;
        }
    }

    /** The day's number in its year (1 January is 1), -1 for a date that does not exist. */
    public static int dayOfYear(int year, int month, int day) {
        int last = daysInMonth(year, month);
        if (last < 0 || day < 1 || day > last) {
            return -1;
        }
        int total = day;
        for (int m = 1; m < month; m++) {
            total += daysInMonth(year, m);
        }
        return total;
    }

    /** Days from the first date to the second within one year (negative when the second is earlier). */
    public static int daysBetween(int year, int fromMonth, int fromDay, int toMonth, int toDay) {
        return dayOfYear(year, toMonth, toDay) - dayOfYear(year, fromMonth, fromDay);
    }
}
''', '''package com.example.shelf;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

import org.junit.jupiter.api.Test;

class DatesTest {
    @Test
    void leapYears() {
        assertTrue(Dates.isLeapYear(2024));
        assertTrue(Dates.isLeapYear(2000));
        assertFalse(Dates.isLeapYear(1900));
        assertFalse(Dates.isLeapYear(2023));
    }

    @Test
    void monthLengths() {
        assertEquals(28, Dates.daysInMonth(2023, 2));
        assertEquals(29, Dates.daysInMonth(2024, 2));
        assertEquals(30, Dates.daysInMonth(2024, 4));
        assertEquals(31, Dates.daysInMonth(2024, 12));
        assertEquals(-1, Dates.daysInMonth(2024, 13));
    }

    @Test
    void dayNumbers() {
        assertEquals(1, Dates.dayOfYear(2023, 1, 1));
        assertEquals(60, Dates.dayOfYear(2023, 3, 1));
        assertEquals(366, Dates.dayOfYear(2024, 12, 31));
        assertEquals(-1, Dates.dayOfYear(2023, 2, 29));
        assertEquals(-1, Dates.dayOfYear(2023, 5, 0));
    }

    @Test
    void daysBetweenDates() {
        assertEquals(14, Dates.daysBetween(2024, 2, 20, 3, 5));
        assertEquals(-1, Dates.daysBetween(2023, 1, 2, 1, 1));
    }
}
''', [("        return (year % 4 == 0 && year % 100 != 0) || year % 400 == 0;", "        return year % 4 == 0;"),
      ("        if (last < 0 || day < 1 || day > last) {", "        if (day > last) {")]),

    "Money": ('''package com.example.shelf;

/** Amounts in cents: parsing, display and fair splits. */
public final class Money {
    private Money() {}

    /** Cents in "12", "12.5" or "12.34" (an optional leading "-"); throws on anything else. */
    public static long parseCents(String s) {
        String t = s.trim();
        boolean negative = t.startsWith("-");
        if (negative) {
            t = t.substring(1);
        }
        String[] parts = t.split("\\\\.", -1);
        if (parts.length > 2 || parts[0].isEmpty()) {
            throw new IllegalArgumentException("not an amount: " + s);
        }
        long cents = Long.parseLong(parts[0]) * 100;
        if (parts.length == 2) {
            String frac = parts[1];
            if (frac.isEmpty() || frac.length() > 2) {
                throw new IllegalArgumentException("not an amount: " + s);
            }
            cents += Long.parseLong(frac.length() == 1 ? frac + "0" : frac);
        }
        return negative ? -cents : cents;
    }

    /** "1,234.05" style, with a leading "-" for negative amounts. */
    public static String format(long cents) {
        long abs = Math.abs(cents);
        String whole = Long.toString(abs / 100);
        StringBuilder grouped = new StringBuilder();
        for (int i = 0; i < whole.length(); i++) {
            if (i > 0 && (whole.length() - i) % 3 == 0) {
                grouped.append(',');
            }
            grouped.append(whole.charAt(i));
        }
        String out = grouped + "." + String.format("%02d", abs % 100);
        return cents < 0 ? "-" + out : out;
    }

    /** {@code total} split into {@code parts} shares that differ by at most a cent, larger shares first. */
    public static long[] split(long total, int parts) {
        if (parts <= 0) {
            throw new IllegalArgumentException("parts must be positive");
        }
        long[] out = new long[parts];
        long base = total / parts;
        long rest = total % parts;
        for (int i = 0; i < parts; i++) {
            out[i] = base;
            if (i < rest) {
                out[i] += 1;
            }
        }
        return out;
    }
}
''', '''package com.example.shelf;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

import org.junit.jupiter.api.Test;

class MoneyTest {
    @Test
    void parsesAmounts() {
        assertEquals(1234, Money.parseCents("12.34"));
        assertEquals(1250, Money.parseCents("12.5"));
        assertEquals(700, Money.parseCents(" 7 "));
        assertEquals(-305, Money.parseCents("-3.05"));
    }

    @Test
    void rejectsBadAmounts() {
        assertThrows(IllegalArgumentException.class, () -> Money.parseCents("1.234"));
        assertThrows(IllegalArgumentException.class, () -> Money.parseCents(".5"));
        assertThrows(IllegalArgumentException.class, () -> Money.parseCents("1.2.3"));
    }

    @Test
    void formatsWithGroups() {
        assertEquals("1,234.05", Money.format(123405));
        assertEquals("0.07", Money.format(7));
        assertEquals("-1,000,000.00", Money.format(-100000000));
        assertEquals("999.99", Money.format(99999));
    }

    @Test
    void splitsFairly() {
        assertArrayEquals(new long[] {34, 33, 33}, Money.split(100, 3));
        assertArrayEquals(new long[] {5, 5}, Money.split(10, 2));
        assertThrows(IllegalArgumentException.class, () -> Money.split(10, 0));
    }
}
''', [('            cents += Long.parseLong(frac.length() == 1 ? frac + "0" : frac);',
       "            cents += Long.parseLong(frac);"),
      ("            if (i < rest) {\n                out[i] += 1;\n            }\n", "")]),

    "Library": ('''package com.example.shelf;

import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.TreeMap;

/** Copies of titles and who has them out. */
public class Library {
    /** Cents per day late, and the most a single loan can cost. */
    public static final int FEE_PER_DAY = 25;
    public static final int FEE_CAP = 1000;

    private final Map<String, Integer> copies = new TreeMap<>();
    private final Map<String, List<String>> loans = new TreeMap<>();

    public void addCopies(String title, int n) {
        if (n <= 0) {
            throw new IllegalArgumentException("add at least one copy");
        }
        copies.merge(title, n, Integer::sum);
    }

    /** Copies on the shelf now. */
    public int available(String title) {
        int owned = copies.getOrDefault(title, 0);
        return owned - loans.getOrDefault(title, List.of()).size();
    }

    /** Lends a copy; false when none is on the shelf or the member already has one. */
    public boolean checkout(String title, String member) {
        List<String> out = loans.computeIfAbsent(title, t -> new ArrayList<>());
        if (available(title) <= 0 || out.contains(member)) {
            return false;
        }
        out.add(member);
        return true;
    }

    /** Takes a copy back; false when the member did not have it. */
    public boolean giveBack(String title, String member) {
        List<String> out = loans.get(title);
        if (out == null || !out.remove(member)) {
            return false;
        }
        return true;
    }

    /** Titles the member has out, in title order. */
    public List<String> loansOf(String member) {
        List<String> titles = new ArrayList<>();
        for (Map.Entry<String, List<String>> e : loans.entrySet()) {
            if (e.getValue().contains(member)) {
                titles.add(e.getKey());
            }
        }
        return titles;
    }

    /** The fee for a loan returned {@code daysLate} days late: a grace day, then per day, capped. */
    public static int lateFee(int daysLate) {
        if (daysLate <= 1) {
            return 0;
        }
        int fee = (daysLate - 1) * FEE_PER_DAY;
        return Math.min(fee, FEE_CAP);
    }

    /** The title with the most copies out, null when nothing is lent. */
    public String mostBorrowed() {
        String best = null;
        int most = 0;
        for (Map.Entry<String, List<String>> e : loans.entrySet()) {
            if (e.getValue().size() > most) {
                most = e.getValue().size();
                best = e.getKey();
            }
        }
        return best;
    }
}
''', '''package com.example.shelf;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.util.List;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;

class LibraryTest {
    private Library lib;

    @BeforeEach
    void stock() {
        lib = new Library();
        lib.addCopies("Dune", 2);
        lib.addCopies("Emma", 1);
    }

    @Test
    void addCopiesAccumulates() {
        lib.addCopies("Dune", 3);
        assertEquals(5, lib.available("Dune"));
        assertEquals(0, lib.available("Ulysses"));
        assertThrows(IllegalArgumentException.class, () -> lib.addCopies("Emma", 0));
    }

    @Test
    void checkoutUntilTheShelfIsEmpty() {
        assertTrue(lib.checkout("Emma", "ann"));
        assertFalse(lib.checkout("Emma", "bob"));
        assertEquals(0, lib.available("Emma"));
        assertFalse(lib.checkout("Ulysses", "ann"));
    }

    @Test
    void oneCopyPerMember() {
        assertTrue(lib.checkout("Dune", "ann"));
        assertFalse(lib.checkout("Dune", "ann"));
        assertEquals(1, lib.available("Dune"));
    }

    @Test
    void giveBackFreesACopy() {
        lib.checkout("Emma", "ann");
        assertFalse(lib.giveBack("Emma", "bob"));
        assertTrue(lib.giveBack("Emma", "ann"));
        assertEquals(1, lib.available("Emma"));
        assertFalse(lib.giveBack("Dune", "ann"));
    }

    @Test
    void loansOfAMember() {
        lib.checkout("Emma", "ann");
        lib.checkout("Dune", "ann");
        lib.checkout("Dune", "bob");
        assertEquals(List.of("Dune", "Emma"), lib.loansOf("ann"));
        assertEquals(List.of("Dune"), lib.loansOf("bob"));
        assertEquals("Dune", lib.mostBorrowed());
    }

    @Test
    void nothingBorrowed() {
        assertNull(lib.mostBorrowed());
    }

    @Test
    void lateFees() {
        assertEquals(0, Library.lateFee(0));
        assertEquals(0, Library.lateFee(1));
        assertEquals(50, Library.lateFee(3));
        assertEquals(1000, Library.lateFee(90));
    }
}
''', [("        if (available(title) <= 0 || out.contains(member)) {", "        if (available(title) <= 0) {"),
      ("        int fee = (daysLate - 1) * FEE_PER_DAY;\n        return Math.min(fee, FEE_CAP);",
       "        return daysLate * FEE_PER_DAY;")]),
}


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
    main, test = repo / "src" / "main" / "java" / PKG, repo / "src" / "test" / "java" / PKG
    main.mkdir(parents=True)
    (repo / "pom.xml").write_text(POM)
    (repo / ".gitignore").write_text("/target\n")
    for name, (code, _, fixes) in CLASSES.items():
        (main / f"{name}.java").write_text(_early(code, fixes))
    git("add", ".")
    git("commit", "-qm", "First versions of the lending library helpers")
    test.mkdir(parents=True)
    for name, (code, tests, _) in CLASSES.items():
        (main / f"{name}.java").write_text(code)
        (test / f"{name}Test.java").write_text(tests)
        git("add", ".")
        git("commit", "-qm", f"Fix {name} edge cases and cover them with tests")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    create(parser.parse_args().destination)


if __name__ == "__main__":
    main()
