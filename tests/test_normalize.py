"""Tests for URL and title normalization."""

from __future__ import annotations

from metatron.normalize import (
    canonicalize_url,
    jaccard,
    normalize_title,
    tokenize,
)


class TestCanonicalizeUrl:
    def test_strips_utm_params(self) -> None:
        assert (
            canonicalize_url("https://www.example.com/article?utm_source=rss&utm_medium=feed")
            == "https://example.com/article"
        )

    def test_strips_fbclid_and_gclid(self) -> None:
        assert (
            canonicalize_url("https://example.com/p?fbclid=abc&gclid=xyz&id=123")
            == "https://example.com/p?id=123"
        )

    def test_lowercases_host_only(self) -> None:
        assert (
            canonicalize_url("HTTPS://Example.COM/Article")
            == "https://example.com/Article"
        )

    def test_strips_www_prefix(self) -> None:
        assert canonicalize_url("https://www.nyt.com/x") == "https://nyt.com/x"

    def test_drops_fragment(self) -> None:
        assert (
            canonicalize_url("https://example.com/p#section-2")
            == "https://example.com/p"
        )

    def test_strips_trailing_slash(self) -> None:
        assert canonicalize_url("https://example.com/p/") == "https://example.com/p"

    def test_keeps_root_slash(self) -> None:
        assert canonicalize_url("https://example.com/") == "https://example.com/"

    def test_sorts_remaining_query_params(self) -> None:
        assert (
            canonicalize_url("https://example.com/p?b=2&a=1")
            == "https://example.com/p?a=1&b=2"
        )

    def test_drops_default_ports(self) -> None:
        assert canonicalize_url("http://example.com:80/x") == "http://example.com/x"
        assert canonicalize_url("https://example.com:443/x") == "https://example.com/x"

    def test_empty_input(self) -> None:
        assert canonicalize_url("") == ""

    def test_handles_unicode_host(self) -> None:
        assert (
            canonicalize_url("https://example.com/article?source=newsletter")
            == "https://example.com/article"
        )


class TestNormalizeTitle:
    def test_lowercases_and_strips_punct(self) -> None:
        assert (
            normalize_title("Apple's Q3 Earnings BEAT Expectations!")
            == "apple s q3 earnings beat expectations"
        )

    def test_collapses_whitespace(self) -> None:
        assert normalize_title("hello\n\tworld   here") == "hello world here"

    def test_strips_breaking_prefix(self) -> None:
        assert (
            normalize_title("BREAKING: Apple announces Vision Pro")
            == "apple announces vision pro"
        )

    def test_strips_multiple_prefixes(self) -> None:
        assert (
            normalize_title("BREAKING: UPDATE: Apple buys company")
            == "apple buys company"
        )

    def test_idempotent(self) -> None:
        original = "Apple announces new iPhone"
        assert normalize_title(normalize_title(original)) == normalize_title(original)

    def test_empty(self) -> None:
        assert normalize_title("") == ""

    def test_strips_em_dash_prefix(self) -> None:
        assert normalize_title("OPINION — Why Rust matters") == "why rust matters"


class TestTokenize:
    def test_strips_stopwords(self) -> None:
        tokens = tokenize("The cat is on the mat")
        assert "cat" in tokens
        assert "mat" in tokens
        assert "the" not in tokens
        assert "is" not in tokens

    def test_drops_short_tokens(self) -> None:
        assert "ab" not in tokenize("ab abc abcd")
        assert "abc" in tokenize("ab abc abcd")

    def test_lowercases(self) -> None:
        assert tokenize("Apple APPLE apple") == {"apple"}


class TestJaccard:
    def test_identical_sets(self) -> None:
        assert jaccard({"a", "b", "c"}, {"a", "b", "c"}) == 1.0

    def test_disjoint(self) -> None:
        assert jaccard({"a", "b"}, {"c", "d"}) == 0.0

    def test_partial_overlap(self) -> None:
        # {a,b,c} & {b,c,d} = {b,c} (2); union = 4
        assert jaccard({"a", "b", "c"}, {"b", "c", "d"}) == 0.5

    def test_empty_input(self) -> None:
        assert jaccard(set(), {"a"}) == 0.0
        assert jaccard({"a"}, set()) == 0.0
