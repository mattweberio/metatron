"""Tests for feedback signal extraction — pure functions."""

from metatron.domain.extractors import extract_signal, extract_category, extract_source


class TestExtractSignal:
    """Extract positive/negative signal from feedback memories."""

    def test_structured_metadata_positive(self) -> None:
        assert extract_signal({"metadata": {"signal": "positive"}}) == "positive"

    def test_structured_metadata_negative(self) -> None:
        assert extract_signal({"metadata": {"signal": "negative"}}) == "negative"

    def test_rating_good(self) -> None:
        assert extract_signal({"metadata": {"rating": "good"}}) == "positive"

    def test_rating_bad(self) -> None:
        assert extract_signal({"metadata": {"rating": "bad"}}) == "negative"

    def test_prefer_tag(self) -> None:
        assert extract_signal({"tags": ["metatron:feedback:prefer:ai"]}) == "positive"

    def test_avoid_tag(self) -> None:
        assert extract_signal({"tags": ["sentinel:feedback:avoid:crypto"]}) == "negative"

    def test_legacy_prefer_tag(self) -> None:
        assert extract_signal({"tags": ["sentinel:feedback:prefer:tech"]}) == "positive"

    def test_content_user_liked(self) -> None:
        assert extract_signal({"content": 'User liked article: "Test" (ai)'}) == "positive"

    def test_content_user_disliked(self) -> None:
        assert extract_signal({"content": 'User disliked article: "Test" (crypto)'}) == "negative"

    def test_content_case_insensitive(self) -> None:
        assert extract_signal({"content": "user liked something"}) == "positive"

    def test_no_signal(self) -> None:
        assert extract_signal({"content": "Random memory about coding"}) == ""

    def test_empty_memory(self) -> None:
        assert extract_signal({}) == ""

    def test_metadata_takes_priority_over_tags(self) -> None:
        mem = {"metadata": {"signal": "positive"}, "tags": ["sentinel:feedback:avoid:ai"]}
        assert extract_signal(mem) == "positive"

    def test_tags_take_priority_over_content(self) -> None:
        mem = {"tags": ["metatron:feedback:avoid:ai"], "content": "User liked article"}
        assert extract_signal(mem) == "negative"


class TestExtractCategory:
    """Extract category from feedback memories."""

    def test_from_metadata(self) -> None:
        assert extract_category({"metadata": {"category": "ai"}}) == "ai"

    def test_from_prefer_tag(self) -> None:
        assert extract_category({"tags": ["metatron:feedback:prefer:tech"]}) == "tech"

    def test_from_avoid_tag(self) -> None:
        assert extract_category({"tags": ["sentinel:feedback:avoid:crypto"]}) == "crypto"

    def test_from_content_parens(self) -> None:
        mem = {"content": 'User liked article: "Test Article" (ai). Source: HN.'}
        assert extract_category(mem) == "ai"

    def test_empty(self) -> None:
        assert extract_category({}) == ""

    def test_metadata_priority_over_tags(self) -> None:
        mem = {"metadata": {"category": "writing"}, "tags": ["metatron:feedback:prefer:tech"]}
        assert extract_category(mem) == "writing"


class TestExtractSource:
    """Extract source from feedback memories."""

    def test_from_article_source(self) -> None:
        assert extract_source({"metadata": {"article_source": "Hacker News"}}) == "Hacker News"

    def test_from_source_field(self) -> None:
        assert extract_source({"metadata": {"source": "TechCrunch"}}) == "TechCrunch"

    def test_filters_placeholder_source(self) -> None:
        assert extract_source({"metadata": {"source": "homura-sentinel"}}) == ""

    def test_filters_metatron_placeholder(self) -> None:
        assert extract_source({"metadata": {"source": "metatron"}}) == ""

    def test_from_content(self) -> None:
        mem = {"content": 'User liked article: "Test" (ai). Source: BBC News.'}
        assert extract_source(mem) == "BBC News"

    def test_article_source_priority(self) -> None:
        mem = {"metadata": {"article_source": "HN", "source": "homura-sentinel"}}
        assert extract_source(mem) == "HN"

    def test_source_with_period_in_name(self) -> None:
        mem = {"content": 'User liked article: "Test" (dev). Source: Dev.to.'}
        assert extract_source(mem) == "Dev.to"

    def test_empty(self) -> None:
        assert extract_source({}) == ""
