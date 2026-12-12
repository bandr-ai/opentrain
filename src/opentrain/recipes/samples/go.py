"""A small offline Go module with a real-looking history, for trying generated tasks on Go.

``storekit``: money, dates, text, validation and stats helpers (standard library only, so no ``go.sum``),
table-driven tests per package. The history starts with imperfect versions and then fixes them one commit
at a time, each fix with the test rows that catch the old behaviour: level 1 has functions to break, level 2
has small real commits to undo.
"""

from __future__ import annotations

import argparse
import subprocess
from pathlib import Path

GO_MOD = "module example.com/storekit\n\ngo 1.23\n"

README = """# storekit

Helpers a small online shop needs: prices in cents, due dates, receipt text, input checks and report stats.

    go test ./...
"""

MONEY = r'''// Package money handles prices as whole cents so sums never drift.
package money

import (
	"errors"
	"fmt"
	"strconv"
	"strings"
)

// Cents is an amount of money in hundredths of the currency unit.
type Cents int64

// ErrFormat is returned when a price string cannot be read.
var ErrFormat = errors.New("money: bad amount")

// Parse reads "12.34", "-0.5", "$1,200" or "7" into cents.
func Parse(s string) (Cents, error) {
	s = strings.TrimSpace(s)
	neg := false
	if strings.HasPrefix(s, "-") {
		neg = true
		s = s[1:]
	}
	s = strings.TrimPrefix(s, "$")
	s = strings.ReplaceAll(s, ",", "")
	whole, frac, _ := strings.Cut(s, ".")
	if whole == "" && frac == "" {
		return 0, ErrFormat
	}
	if len(frac) > 2 {
		return 0, ErrFormat
	}
	for len(frac) < 2 {
		frac += "0"
	}
	if whole == "" {
		whole = "0"
	}
	if !digits(whole) || !digits(frac) {
		return 0, ErrFormat
	}
	w, err := strconv.ParseInt(whole, 10, 64)
	if err != nil {
		return 0, ErrFormat
	}
	f, _ := strconv.ParseInt(frac, 10, 64)
	c := Cents(w*100 + f)
	if neg {
		c = -c
	}
	return c, nil
}

func digits(s string) bool {
	for _, r := range s {
		if r < '0' || r > '9' {
			return false
		}
	}
	return true
}

// Format writes cents as "$1,234.56" ("-$0.05" for a negative amount).
func Format(c Cents) string {
	sign := ""
	if c < 0 {
		sign = "-"
		c = -c
	}
	whole := strconv.FormatInt(int64(c/100), 10)
	var b strings.Builder
	for i, r := range whole {
		if i > 0 && (len(whole)-i)%3 == 0 {
			b.WriteByte(',')
		}
		b.WriteRune(r)
	}
	return sign + "$" + b.String() + fmt.Sprintf(".%02d", int64(c%100))
}

// Split divides a non-negative total into n shares that add up to it and differ by at most one cent.
// The first shares get the extra cents.
func Split(total Cents, n int) []Cents {
	if n <= 0 {
		return nil
	}
	share := total / Cents(n)
	rest := total % Cents(n)
	out := make([]Cents, n)
	for i := range out {
		out[i] = share
		if Cents(i) < rest {
			out[i]++
		}
	}
	return out
}

// Discount takes percent off price, rounding half a cent in the shop's favour.
func Discount(price Cents, percent int) Cents {
	if percent <= 0 {
		return price
	}
	if percent >= 100 {
		return 0
	}
	off := (int64(price)*int64(percent) + 50) / 100
	return price - Cents(off)
}
'''

MONEY_TEST = r'''package money

import (
	"slices"
	"testing"
)

func TestParse(t *testing.T) {
	cases := []struct {
		in   string
		want Cents
		err  bool
	}{
		{"12.34", 1234, false},
		{"7", 700, false},
		{"$1,200.5", 120050, false},
		{".99", 99, false},
		{"", 0, true},
		{"abc", 0, true},
		{"1.2.3", 0, true},
		{"-1.50", -150, false},
		{"1.234", 0, true},
	}
	for _, c := range cases {
		got, err := Parse(c.in)
		if (err != nil) != c.err {
			t.Errorf("Parse(%q) error = %v, want error: %v", c.in, err, c.err)
			continue
		}
		if got != c.want {
			t.Errorf("Parse(%q) = %d, want %d", c.in, got, c.want)
		}
	}
}

func TestFormat(t *testing.T) {
	cases := []struct {
		in   Cents
		want string
	}{
		{0, "$0.00"},
		{5, "$0.05"},
		{123456, "$1,234.56"},
		{-150, "-$1.50"},
		{100000000, "$1,000,000.00"},
	}
	for _, c := range cases {
		if got := Format(c.in); got != c.want {
			t.Errorf("Format(%d) = %q, want %q", c.in, got, c.want)
		}
	}
}

func TestSplit(t *testing.T) {
	cases := []struct {
		total Cents
		n     int
		want  []Cents
	}{
		{90, 3, []Cents{30, 30, 30}},
		{100, 3, []Cents{34, 33, 33}},
		{7, 2, []Cents{4, 3}},
		{0, 2, []Cents{0, 0}},
		{5, 0, nil},
	}
	for _, c := range cases {
		if got := Split(c.total, c.n); !slices.Equal(got, c.want) {
			t.Errorf("Split(%d, %d) = %v, want %v", c.total, c.n, got, c.want)
		}
	}
}

func TestDiscount(t *testing.T) {
	cases := []struct {
		price   Cents
		percent int
		want    Cents
	}{
		{1000, 10, 900},
		{999, 50, 499},
		{1000, 0, 1000},
		{1000, 150, 0},
		{1, 50, 0},
	}
	for _, c := range cases {
		if got := Discount(c.price, c.percent); got != c.want {
			t.Errorf("Discount(%d, %d) = %d, want %d", c.price, c.percent, got, c.want)
		}
	}
}
'''

TEXT = r'''// Package textutil formats short strings for labels, links and receipts.
package textutil

import (
	"strings"
	"unicode"
)

// Slug lower-cases s and joins its words with single dashes: "Hello, World!" becomes "hello-world".
func Slug(s string) string {
	var b strings.Builder
	dash := false
	for _, r := range strings.ToLower(s) {
		if unicode.IsLetter(r) || unicode.IsDigit(r) {
			if dash && b.Len() > 0 {
				b.WriteByte('-')
			}
			b.WriteRune(r)
			dash = false
		} else {
			dash = true
		}
	}
	return b.String()
}

// Truncate shortens s to at most limit runes, ending in "..." when it cut something off.
func Truncate(s string, limit int) string {
	r := []rune(s)
	if len(r) <= limit {
		return s
	}
	if limit <= 3 {
		return string(r[:limit])
	}
	return string(r[:limit-3]) + "..."
}

// Wrap breaks s into lines of at most width runes, splitting only between words.
// A word longer than width gets a line of its own.
func Wrap(s string, width int) []string {
	var lines []string
	line := ""
	for _, w := range strings.Fields(s) {
		switch {
		case line == "":
			line = w
		case len([]rune(line))+1+len([]rune(w)) <= width:
			line += " " + w
		default:
			lines = append(lines, line)
			line = w
		}
	}
	if line != "" {
		lines = append(lines, line)
	}
	return lines
}

// Initials is the upper-cased first letter of each word, at most three: "ada king lovelace" is "AKL".
func Initials(name string) string {
	var b strings.Builder
	n := 0
	for _, w := range strings.Fields(name) {
		if n == 3 {
			break
		}
		b.WriteRune(unicode.ToUpper([]rune(w)[0]))
		n++
	}
	return b.String()
}

// Line lays out a receipt line: left, then right flush to width, with at least one space between.
func Line(left, right string, width int) string {
	gap := width - len([]rune(left)) - len([]rune(right))
	if gap < 1 {
		gap = 1
	}
	return left + strings.Repeat(" ", gap) + right
}
'''

TEXT_TEST = r'''package textutil

import (
	"slices"
	"testing"
)

func TestSlug(t *testing.T) {
	cases := []struct{ in, want string }{
		{"hello", "hello"},
		{"Go Tips", "go-tips"},
		{"Hello, World!", "hello-world"},
		{"  spaced  out ", "spaced-out"},
		{"a--b", "a-b"},
	}
	for _, c := range cases {
		if got := Slug(c.in); got != c.want {
			t.Errorf("Slug(%q) = %q, want %q", c.in, got, c.want)
		}
	}
}

func TestTruncate(t *testing.T) {
	cases := []struct {
		in    string
		limit int
		want  string
	}{
		{"hello", 10, "hello"},
		{"hello", 5, "hello"},
		{"hello world", 8, "hello..."},
		{"héllo wörld", 8, "héllo..."},
		{"abcdef", 2, "ab"},
	}
	for _, c := range cases {
		if got := Truncate(c.in, c.limit); got != c.want {
			t.Errorf("Truncate(%q, %d) = %q, want %q", c.in, c.limit, got, c.want)
		}
	}
}

func TestWrap(t *testing.T) {
	cases := []struct {
		in    string
		width int
		want  []string
	}{
		{"the quick brown fox", 10, []string{"the quick", "brown fox"}},
		{"a b c", 3, []string{"a b", "c"}},
		{"supercalifragilistic is long", 5, []string{"supercalifragilistic", "is", "long"}},
		{"", 5, nil},
	}
	for _, c := range cases {
		if got := Wrap(c.in, c.width); !slices.Equal(got, c.want) {
			t.Errorf("Wrap(%q, %d) = %q, want %q", c.in, c.width, got, c.want)
		}
	}
}

func TestInitials(t *testing.T) {
	cases := []struct{ in, want string }{
		{"ada king lovelace", "AKL"},
		{"grace hopper", "GH"},
		{"one two three four", "OTT"},
		{"  ", ""},
	}
	for _, c := range cases {
		if got := Initials(c.in); got != c.want {
			t.Errorf("Initials(%q) = %q, want %q", c.in, got, c.want)
		}
	}
}

func TestLine(t *testing.T) {
	cases := []struct {
		left, right string
		width       int
		want        string
	}{
		{"Coffee", "$3.50", 16, "Coffee     $3.50"},
		{"Tea", "$2", 5, "Tea $2"},
		{"A long item name", "$1", 10, "A long item name $1"},
	}
	for _, c := range cases {
		if got := Line(c.left, c.right, c.width); got != c.want {
			t.Errorf("Line(%q, %q, %d) = %q, want %q", c.left, c.right, c.width, got, c.want)
		}
	}
}
'''

DATES = r'''// Package dates does calendar math on plain dates (no clock, no time zones).
package dates

import (
	"errors"
	"time"
)

// ErrDate is returned for text that is not a real YYYY-MM-DD date.
var ErrDate = errors.New("dates: want YYYY-MM-DD")

// IsLeap reports whether year has a February 29.
func IsLeap(year int) bool {
	if year%400 == 0 {
		return true
	}
	if year%100 == 0 {
		return false
	}
	return year%4 == 0
}

// DaysIn is the number of days in month (1-12) of year, 0 for a month out of range.
func DaysIn(year, month int) int {
	switch month {
	case 2:
		if IsLeap(year) {
			return 29
		}
		return 28
	case 4, 6, 9, 11:
		return 30
	}
	if month < 1 || month > 12 {
		return 0
	}
	return 31
}

// AddMonths moves d by n months, keeping the day but clamping it to the end of a shorter month:
// January 31 plus one month is the last day of February.
func AddMonths(d time.Time, n int) time.Time {
	y, m, day := d.Date()
	total := int(m) - 1 + n
	y += total / 12
	mi := total % 12
	if mi < 0 {
		mi += 12
		y--
	}
	if last := DaysIn(y, mi+1); day > last {
		day = last
	}
	return time.Date(y, time.Month(mi+1), day, 0, 0, 0, 0, time.UTC)
}

// BusinessDays counts the weekdays from start up to but not including end (0 when end is not after start).
func BusinessDays(start, end time.Time) int {
	n := 0
	for d := start; d.Before(end); d = d.AddDate(0, 0, 1) {
		if wd := d.Weekday(); wd != time.Saturday && wd != time.Sunday {
			n++
		}
	}
	return n
}

// Parse reads a YYYY-MM-DD date, rejecting days that do not exist (2023-02-29).
func Parse(s string) (time.Time, error) {
	if len(s) != 10 || s[4] != '-' || s[7] != '-' {
		return time.Time{}, ErrDate
	}
	d, err := time.Parse("2006-01-02", s)
	if err != nil {
		return time.Time{}, ErrDate
	}
	return d, nil
}

// Age is the number of whole years from birth to on.
func Age(birth, on time.Time) int {
	years := on.Year() - birth.Year()
	if on.Month() < birth.Month() || (on.Month() == birth.Month() && on.Day() < birth.Day()) {
		years--
	}
	return years
}
'''

DATES_TEST = r'''package dates

import (
	"testing"
	"time"
)

func day(s string) time.Time {
	d, err := time.Parse("2006-01-02", s)
	if err != nil {
		panic(err)
	}
	return d
}

func TestIsLeap(t *testing.T) {
	cases := []struct {
		year int
		want bool
	}{
		{2024, true},
		{2023, false},
		{1900, false},
		{2000, true},
		{2100, false},
	}
	for _, c := range cases {
		if got := IsLeap(c.year); got != c.want {
			t.Errorf("IsLeap(%d) = %v, want %v", c.year, got, c.want)
		}
	}
}

func TestDaysIn(t *testing.T) {
	cases := []struct{ year, month, want int }{
		{2023, 2, 28},
		{2024, 2, 29},
		{2024, 4, 30},
		{2024, 12, 31},
		{2024, 1, 31},
		{2024, 13, 0},
		{2024, 0, 0},
	}
	for _, c := range cases {
		if got := DaysIn(c.year, c.month); got != c.want {
			t.Errorf("DaysIn(%d, %d) = %d, want %d", c.year, c.month, got, c.want)
		}
	}
}

func TestAddMonths(t *testing.T) {
	cases := []struct {
		from string
		n    int
		want string
	}{
		{"2024-01-15", 1, "2024-02-15"},
		{"2024-11-10", 3, "2025-02-10"},
		{"2024-01-31", 1, "2024-02-29"},
		{"2023-01-31", 1, "2023-02-28"},
		{"2024-03-31", -1, "2024-02-29"},
		{"2024-01-10", -13, "2022-12-10"},
	}
	for _, c := range cases {
		if got := AddMonths(day(c.from), c.n); !got.Equal(day(c.want)) {
			t.Errorf("AddMonths(%s, %d) = %s, want %s", c.from, c.n, got.Format("2006-01-02"), c.want)
		}
	}
}

func TestBusinessDays(t *testing.T) {
	cases := []struct {
		start, end string
		want       int
	}{
		{"2024-06-03", "2024-06-10", 5},
		{"2024-06-01", "2024-06-03", 0},
		{"2024-06-07", "2024-06-11", 2},
		{"2024-06-10", "2024-06-03", 0},
	}
	for _, c := range cases {
		if got := BusinessDays(day(c.start), day(c.end)); got != c.want {
			t.Errorf("BusinessDays(%s, %s) = %d, want %d", c.start, c.end, got, c.want)
		}
	}
}

func TestParse(t *testing.T) {
	good := []string{"2024-02-29", "1999-12-31"}
	for _, s := range good {
		d, err := Parse(s)
		if err != nil || d.Format("2006-01-02") != s {
			t.Errorf("Parse(%q) = %v, %v", s, d, err)
		}
	}
	bad := []string{"2023-02-29", "2024-2-09", "2024/02/09", "", "2024-13-01"}
	for _, s := range bad {
		if _, err := Parse(s); err == nil {
			t.Errorf("Parse(%q) should fail", s)
		}
	}
}

func TestAge(t *testing.T) {
	birth := day("2000-06-15")
	cases := []struct {
		on   string
		want int
	}{
		{"2024-06-14", 23},
		{"2024-06-15", 24},
		{"2024-12-01", 24},
		{"2024-01-20", 23},
	}
	for _, c := range cases {
		if got := Age(birth, day(c.on)); got != c.want {
			t.Errorf("Age(2000-06-15, %s) = %d, want %d", c.on, got, c.want)
		}
	}
}
'''

VALIDATE = r'''// Package validate checks customer input before it reaches an order.
package validate

import (
	"errors"
	"strings"
	"unicode"
)

// Email does a light check of an address: one @, a name before it, a dotted domain after it, no spaces.
func Email(s string) error {
	if strings.ContainsAny(s, " \t") {
		return errors.New("email has spaces")
	}
	local, domain, ok := strings.Cut(s, "@")
	if !ok || local == "" {
		return errors.New("email needs a name before @")
	}
	if strings.Contains(domain, "@") {
		return errors.New("email has more than one @")
	}
	dot := strings.LastIndex(domain, ".")
	if dot <= 0 || dot == len(domain)-1 {
		return errors.New("email domain needs a dot")
	}
	return nil
}

// Luhn reports whether a card number (spaces allowed) passes the Luhn checksum.
func Luhn(number string) bool {
	sum, count := 0, 0
	for i := len(number) - 1; i >= 0; i-- {
		c := number[i]
		if c == ' ' {
			continue
		}
		if c < '0' || c > '9' {
			return false
		}
		d := int(c - '0')
		if count%2 == 1 {
			d *= 2
			if d > 9 {
				d -= 9
			}
		}
		sum += d
		count++
	}
	return count > 1 && sum%10 == 0
}

// Password lists what a password is missing; an empty list means it is acceptable.
func Password(p string) []string {
	var lower, upper, digit bool
	for _, r := range p {
		switch {
		case unicode.IsLower(r):
			lower = true
		case unicode.IsUpper(r):
			upper = true
		case unicode.IsDigit(r):
			digit = true
		}
	}
	var problems []string
	if len([]rune(p)) < 8 {
		problems = append(problems, "at least 8 characters")
	}
	if !lower || !upper {
		problems = append(problems, "upper and lower case letters")
	}
	if !digit {
		problems = append(problems, "a digit")
	}
	return problems
}

// Postcode accepts a US ZIP code: five digits, optionally a dash and four more.
func Postcode(s string) bool {
	if len(s) != 5 && len(s) != 10 {
		return false
	}
	for i, r := range s {
		if i == 5 {
			if r != '-' {
				return false
			}
			continue
		}
		if r < '0' || r > '9' {
			return false
		}
	}
	return true
}
'''

VALIDATE_TEST = r'''package validate

import (
	"slices"
	"testing"
)

func TestEmail(t *testing.T) {
	good := []string{"a@b.co", "first.last@shop.example.com"}
	for _, s := range good {
		if err := Email(s); err != nil {
			t.Errorf("Email(%q) = %v, want nil", s, err)
		}
	}
	bad := []string{"", "nobody", "@b.co", "a@b", "a@.co", "a@b.", "a b@c.co", "a@b@c.co"}
	for _, s := range bad {
		if Email(s) == nil {
			t.Errorf("Email(%q) = nil, want an error", s)
		}
	}
}

func TestLuhn(t *testing.T) {
	cases := []struct {
		in   string
		want bool
	}{
		{"79927398713", true},
		{"4111 1111 1111 1111", true},
		{"79927398710", false},
		{"4111 1111 1111 1112", false},
		{"0", false},
		{"4111-1111", false},
	}
	for _, c := range cases {
		if got := Luhn(c.in); got != c.want {
			t.Errorf("Luhn(%q) = %v, want %v", c.in, got, c.want)
		}
	}
}

func TestPassword(t *testing.T) {
	cases := []struct {
		in   string
		want []string
	}{
		{"Tr0ubadour", nil},
		{"short1A", []string{"at least 8 characters"}},
		{"alllowercase1", []string{"upper and lower case letters"}},
		{"NoDigitsHere", []string{"a digit"}},
		{"", []string{"at least 8 characters", "upper and lower case letters", "a digit"}},
	}
	for _, c := range cases {
		if got := Password(c.in); !slices.Equal(got, c.want) {
			t.Errorf("Password(%q) = %q, want %q", c.in, got, c.want)
		}
	}
}

func TestPostcode(t *testing.T) {
	cases := []struct {
		in   string
		want bool
	}{
		{"12345", true},
		{"1234", false},
		{"123456", false},
		{"12a45", false},
		{"12345-6789", true},
		{"12345 6789", false},
		{"12345-678a", false},
	}
	for _, c := range cases {
		if got := Postcode(c.in); got != c.want {
			t.Errorf("Postcode(%q) = %v, want %v", c.in, got, c.want)
		}
	}
}
'''

STATS = r'''// Package stats summarises small samples of numbers for reports.
package stats

import (
	"errors"
	"math"
	"sort"
)

// ErrEmpty is returned when there is nothing to summarise.
var ErrEmpty = errors.New("stats: empty sample")

// Mean is the arithmetic average.
func Mean(xs []float64) (float64, error) {
	if len(xs) == 0 {
		return 0, ErrEmpty
	}
	sum := 0.0
	for _, x := range xs {
		sum += x
	}
	return sum / float64(len(xs)), nil
}

// Median is the middle value, or the mean of the two middle values for an even count. xs is left as is.
func Median(xs []float64) (float64, error) {
	if len(xs) == 0 {
		return 0, ErrEmpty
	}
	s := append([]float64(nil), xs...)
	sort.Float64s(s)
	mid := len(s) / 2
	if len(s)%2 == 0 {
		return (s[mid-1] + s[mid]) / 2, nil
	}
	return s[mid], nil
}

// Percentile is the nearest-rank percentile: the smallest value with at least p percent of the sample at
// or below it.
func Percentile(xs []float64, p float64) (float64, error) {
	if len(xs) == 0 {
		return 0, ErrEmpty
	}
	if p < 0 || p > 100 {
		return 0, errors.New("stats: percentile out of range")
	}
	s := append([]float64(nil), xs...)
	sort.Float64s(s)
	rank := int(math.Ceil(p * float64(len(s)) / 100))
	if rank < 1 {
		rank = 1
	}
	return s[rank-1], nil
}

// Mode is the most common value, ties going to the smallest; ok is false for an empty sample.
func Mode(xs []int) (mode int, ok bool) {
	counts := map[int]int{}
	best := 0
	for _, x := range xs {
		counts[x]++
		c := counts[x]
		if c > best || (c == best && x < mode) {
			best, mode = c, x
		}
	}
	return mode, best > 0
}

// MovingAverage averages each run of window consecutive values; nil when window is out of range.
func MovingAverage(xs []float64, window int) []float64 {
	if window <= 0 || window > len(xs) {
		return nil
	}
	out := make([]float64, 0, len(xs)-window+1)
	sum := 0.0
	for i, x := range xs {
		sum += x
		if i >= window {
			sum -= xs[i-window]
		}
		if i >= window-1 {
			out = append(out, sum/float64(window))
		}
	}
	return out
}
'''

STATS_TEST = r'''package stats

import (
	"slices"
	"testing"
)

func TestMean(t *testing.T) {
	if got, err := Mean([]float64{1, 2, 3, 4}); err != nil || got != 2.5 {
		t.Errorf("Mean(1..4) = %v, %v, want 2.5", got, err)
	}
	if got, _ := Mean([]float64{5}); got != 5 {
		t.Errorf("Mean(5) = %v, want 5", got)
	}
	if _, err := Mean(nil); err == nil {
		t.Error("Mean(nil) should fail")
	}
}

func TestMedian(t *testing.T) {
	cases := []struct {
		in   []float64
		want float64
	}{
		{[]float64{3, 1, 2}, 2},
		{[]float64{5}, 5},
		{[]float64{4, 1, 3, 2}, 2.5},
		{[]float64{1, 10}, 5.5},
	}
	for _, c := range cases {
		if got, err := Median(c.in); err != nil || got != c.want {
			t.Errorf("Median(%v) = %v, %v, want %v", c.in, got, err, c.want)
		}
	}
	in := []float64{3, 1, 2}
	if _, _ = Median(in); in[0] != 3 {
		t.Errorf("Median sorted its input: %v", in)
	}
	if _, err := Median(nil); err == nil {
		t.Error("Median(nil) should fail")
	}
}

func TestPercentile(t *testing.T) {
	xs := []float64{40, 15, 50, 20, 35}
	cases := []struct{ p, want float64 }{
		{30, 20},
		{40, 20},
		{50, 35},
		{100, 50},
		{0, 15},
	}
	for _, c := range cases {
		if got, err := Percentile(xs, c.p); err != nil || got != c.want {
			t.Errorf("Percentile(%v) = %v, %v, want %v", c.p, got, err, c.want)
		}
	}
	if _, err := Percentile(xs, 101); err == nil {
		t.Error("Percentile(101) should fail")
	}
	if _, err := Percentile(nil, 50); err == nil {
		t.Error("Percentile of nothing should fail")
	}
}

func TestMode(t *testing.T) {
	cases := []struct {
		in   []int
		want int
		ok   bool
	}{
		{[]int{1, 2, 2, 3}, 2, true},
		{[]int{3, 1, 3, 1}, 1, true},
		{[]int{7}, 7, true},
		{nil, 0, false},
	}
	for _, c := range cases {
		if got, ok := Mode(c.in); got != c.want || ok != c.ok {
			t.Errorf("Mode(%v) = %d, %v, want %d, %v", c.in, got, ok, c.want, c.ok)
		}
	}
}

func TestMovingAverage(t *testing.T) {
	cases := []struct {
		in     []float64
		window int
		want   []float64
	}{
		{[]float64{1, 2, 3, 4}, 2, []float64{1.5, 2.5, 3.5}},
		{[]float64{1, 2, 3}, 3, []float64{2}},
		{[]float64{1, 2}, 3, nil},
		{[]float64{1, 2}, 0, nil},
	}
	for _, c := range cases {
		if got := MovingAverage(c.in, c.window); !slices.Equal(got, c.want) {
			t.Errorf("MovingAverage(%v, %d) = %v, want %v", c.in, c.window, got, c.want)
		}
	}
}
'''

FILES = {
    "go.mod": GO_MOD, "README.md": README,
    "money/money.go": MONEY, "money/money_test.go": MONEY_TEST,
    "textutil/textutil.go": TEXT, "textutil/textutil_test.go": TEXT_TEST,
    "dates/dates.go": DATES, "dates/dates_test.go": DATES_TEST,
    "validate/validate.go": VALIDATE, "validate/validate_test.go": VALIDATE_TEST,
    "stats/stats.go": STATS, "stats/stats_test.go": STATS_TEST,
}

START = [  # the first commits: which files each adds (in their state before the fixes below)
    ("Start storekit with money and text helpers", ["go.mod", "README.md", "money/", "textutil/"]),
    ("Add calendar helpers for due dates", ["dates/"]),
    ("Add input validation and report stats", ["validate/", "stats/"]),
]


def _rows(anchor: str, *added: str) -> tuple[str, str]:
    """A test table before and after rows go in under ``anchor``."""
    return anchor, anchor + "".join(f"\n\t\t{r}" for r in added)


# Each fix: message, then (file, before, after) edits; the code edit first, then the test rows that catch it.
FIXES = [
    ("Split spreads the leftover cents over the first shares", [
        ("money/money.go", "\tshare := total / Cents(n)\n\tout := make([]Cents, n)\n\tfor i := range out {\n"
         "\t\tout[i] = share\n\t}\n",
         "\tshare := total / Cents(n)\n\trest := total % Cents(n)\n\tout := make([]Cents, n)\n"
         "\tfor i := range out {\n\t\tout[i] = share\n\t\tif Cents(i) < rest {\n\t\t\tout[i]++\n\t\t}\n\t}\n"),
        ("money/money_test.go", *_rows("{90, 3, []Cents{30, 30, 30}},", "{100, 3, []Cents{34, 33, 33}},",
                                       "{7, 2, []Cents{4, 3}},")),
    ]),
    ("Century years are only leap years when divisible by 400", [
        ("dates/dates.go", "func IsLeap(year int) bool {\n\treturn year%4 == 0\n}",
         "func IsLeap(year int) bool {\n\tif year%400 == 0 {\n\t\treturn true\n\t}\n\tif year%100 == 0 {\n"
         "\t\treturn false\n\t}\n\treturn year%4 == 0\n}"),
        ("dates/dates_test.go", *_rows("{2023, false},", "{1900, false},", "{2000, true},", "{2100, false},")),
    ]),
    ("Truncate keeps the ellipsis inside the limit", [
        ("textutil/textutil.go", "\t\treturn s\n\t}\n\treturn string(r[:limit]) + \"...\"\n",
         "\t\treturn s\n\t}\n\tif limit <= 3 {\n\t\treturn string(r[:limit])\n\t}\n"
         "\treturn string(r[:limit-3]) + \"...\"\n"),
        ("textutil/textutil_test.go", *_rows('{"hello", 5, "hello"},', '{"hello world", 8, "hello..."},',
                                             '{"héllo wörld", 8, "héllo..."},', '{"abcdef", 2, "ab"},')),
    ]),
    ("Median of an even count averages the two middle values", [
        ("stats/stats.go", "\tmid := len(s) / 2\n\treturn s[mid], nil\n",
         "\tmid := len(s) / 2\n\tif len(s)%2 == 0 {\n\t\treturn (s[mid-1] + s[mid]) / 2, nil\n\t}\n"
         "\treturn s[mid], nil\n"),
        ("stats/stats_test.go", *_rows("{[]float64{5}, 5},", "{[]float64{4, 1, 3, 2}, 2.5},",
                                       "{[]float64{1, 10}, 5.5},")),
    ]),
    ("Parse negative amounts and refuse fractions of a cent", [
        ("money/money.go", "\ts = strings.TrimSpace(s)\n\ts = strings.TrimPrefix",
         "\ts = strings.TrimSpace(s)\n\tneg := false\n\tif strings.HasPrefix(s, \"-\") {\n\t\tneg = true\n"
         "\t\ts = s[1:]\n\t}\n\ts = strings.TrimPrefix"),
        ("money/money.go", "\t\treturn 0, ErrFormat\n\t}\n\tfor len(frac)",
         "\t\treturn 0, ErrFormat\n\t}\n\tif len(frac) > 2 {\n\t\treturn 0, ErrFormat\n\t}\n\tfor len(frac)"),
        ("money/money.go", "\tc := Cents(w*100 + f)\n\treturn c, nil\n",
         "\tc := Cents(w*100 + f)\n\tif neg {\n\t\tc = -c\n\t}\n\treturn c, nil\n"),
        ("money/money_test.go", *_rows('{"1.2.3", 0, true},', '{"-1.50", -150, false},', '{"1.234", 0, true},')),
    ]),
    ("AddMonths clamps the day to the end of shorter months", [
        ("dates/dates.go", "func AddMonths(d time.Time, n int) time.Time {\n\treturn d.AddDate(0, n, 0)\n}",
         "func AddMonths(d time.Time, n int) time.Time {\n\ty, m, day := d.Date()\n\ttotal := int(m) - 1 + n\n"
         "\ty += total / 12\n\tmi := total % 12\n\tif mi < 0 {\n\t\tmi += 12\n\t\ty--\n\t}\n"
         "\tif last := DaysIn(y, mi+1); day > last {\n\t\tday = last\n\t}\n"
         "\treturn time.Date(y, time.Month(mi+1), day, 0, 0, 0, 0, time.UTC)\n}"),
        ("dates/dates_test.go", *_rows('{"2024-11-10", 3, "2025-02-10"},', '{"2024-01-31", 1, "2024-02-29"},',
                                       '{"2023-01-31", 1, "2023-02-28"},', '{"2024-03-31", -1, "2024-02-29"},',
                                       '{"2024-01-10", -13, "2022-12-10"},')),
    ]),
    ("Slug collapses punctuation and spaces into single dashes", [
        ("textutil/textutil.go", "\tvar b strings.Builder\n\tfor _, r := range strings.ToLower(s) {\n"
         "\t\tif unicode.IsLetter(r) || unicode.IsDigit(r) {\n\t\t\tb.WriteRune(r)\n\t\t} else {\n"
         "\t\t\tb.WriteByte('-')\n\t\t}\n\t}\n",
         "\tvar b strings.Builder\n\tdash := false\n\tfor _, r := range strings.ToLower(s) {\n"
         "\t\tif unicode.IsLetter(r) || unicode.IsDigit(r) {\n\t\t\tif dash && b.Len() > 0 {\n"
         "\t\t\t\tb.WriteByte('-')\n\t\t\t}\n\t\t\tb.WriteRune(r)\n\t\t\tdash = false\n\t\t} else {\n"
         "\t\t\tdash = true\n\t\t}\n\t}\n"),
        ("textutil/textutil_test.go", *_rows('{"Go Tips", "go-tips"},', '{"Hello, World!", "hello-world"},',
                                             '{"  spaced  out ", "spaced-out"},', '{"a--b", "a-b"},')),
    ]),
    ("Accept ZIP+4 postcodes", [
        ("validate/validate.go", "\tif len(s) != 5 {\n\t\treturn false\n\t}\n\tfor _, r := range s {\n",
         "\tif len(s) != 5 && len(s) != 10 {\n\t\treturn false\n\t}\n\tfor i, r := range s {\n"
         "\t\tif i == 5 {\n\t\t\tif r != '-' {\n\t\t\t\treturn false\n\t\t\t}\n\t\t\tcontinue\n\t\t}\n"),
        ("validate/validate_test.go", *_rows('{"12a45", false},', '{"12345-6789", true},',
                                             '{"12345 6789", false},', '{"12345-678a", false},')),
    ]),
]


def _sub(files: dict[str, str], path: str, old: str, new: str) -> None:
    if files[path].count(old) != 1:
        raise ValueError(f"{path}: expected one {old[:40]!r}")
    files[path] = files[path].replace(old, new)


def create(repo: Path) -> None:
    """Write the module at ``repo`` (a new folder) as a git history: three starting commits, then the fixes."""
    repo.mkdir(parents=True, exist_ok=False)

    def git(*args: str) -> None:
        subprocess.run(["git", "-c", "user.name=Sample", "-c", "user.email=sample@example.invalid",
                        "-c", "commit.gpgsign=false", *args], cwd=repo, check=True, capture_output=True)

    def write(files: dict[str, str], paths: list[str]) -> None:
        for p in paths:
            (repo / p).parent.mkdir(parents=True, exist_ok=True)
            (repo / p).write_text(files[p])

    state = dict(FILES)
    for _, edits in reversed(FIXES):
        for path, old, new in reversed(edits):
            _sub(state, path, new, old)
    git("init", "-q", "-b", "main")
    for message, prefixes in START:
        write(state, [p for p in state if any(p == x or p.startswith(x) for x in prefixes if x)])
        git("add", ".")
        git("commit", "-qm", message)
    for message, edits in FIXES:
        for path, old, new in edits:
            _sub(state, path, old, new)
        write(state, sorted({e[0] for e in edits}))
        git("add", ".")
        git("commit", "-qm", message)
    assert state == FILES


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    destination = parser.parse_args().destination
    create(destination)
    print(f"Created sample Go module at {destination.resolve()}")


if __name__ == "__main__":
    main()
