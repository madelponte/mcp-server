"""Tests for tools/web_extract.py — pure HTML -> content helpers."""

from bs4 import BeautifulSoup

from tools.web_extract import (
    _trim_flagged,
    _trim,
    _extract_jsonld,
    _headings_outline,
    _toc_from_jsonld,
    _table_of_contents,
    _description_from_jsonld,
    _page_title,
    _page_description,
    _structured_from_html,
    _structured_section_from_html,
    _standalone_image_description,
    _plain_text_from_html,
    _markdown_from_html,
    _norm_heading,
    _find_section,
)


def _soup(html):
    return BeautifulSoup(html, "lxml")


# --------------------------- trimming ---------------------------

def test_trim_flagged_under_limit():
    text, truncated = _trim_flagged("hello", 100)
    assert text == "hello"
    assert truncated is False


def test_trim_flagged_over_limit():
    text, truncated = _trim_flagged("abcdefghij", 5)
    assert truncated is True
    assert text.startswith("abcde")
    assert "truncated at 5 chars" in text


def test_trim_flagged_limit_zero_disables():
    text, truncated = _trim_flagged("abcdef", 0)
    assert text == "abcdef"
    assert truncated is False


def test_trim_wrapper_returns_text_only():
    assert _trim("abcdef", 3).startswith("abc")
    assert _trim("ab", 100) == "ab"


# --------------------------- JSON-LD ---------------------------

def test_extract_jsonld_single_object():
    html = '<script type="application/ld+json">{"@type":"Article"}</script>'
    out = _extract_jsonld(_soup(html))
    assert out == [{"@type": "Article"}]


def test_extract_jsonld_list_is_flattened():
    html = '<script type="application/ld+json">[{"a":1},{"b":2}]</script>'
    out = _extract_jsonld(_soup(html))
    assert out == [{"a": 1}, {"b": 2}]


def test_extract_jsonld_skips_invalid_json():
    html = '<script type="application/ld+json">{not valid}</script>'
    assert _extract_jsonld(_soup(html)) == []


def test_extract_jsonld_skips_empty():
    html = '<script type="application/ld+json">   </script>'
    assert _extract_jsonld(_soup(html)) == []


# --------------------------- headings outline ---------------------------

def test_headings_outline_levels_and_text():
    html = "<h1>Title</h1><h2>Sub</h2><h3>Deep</h3>"
    out = _headings_outline(_soup(html))
    assert out == [
        {"level": 1, "text": "Title"},
        {"level": 2, "text": "Sub"},
        {"level": 3, "text": "Deep"},
    ]


def test_headings_outline_skips_empty_headings():
    html = "<h1></h1><h2>Real</h2>"
    out = _headings_outline(_soup(html))
    assert out == [{"level": 2, "text": "Real"}]


def test_headings_outline_respects_max_items():
    html = "".join(f"<h2>H{i}</h2>" for i in range(10))
    out = _headings_outline(_soup(html), max_items=3)
    assert len(out) == 3


# --------------------------- TOC from JSON-LD ---------------------------

def test_toc_from_jsonld_recipe_steps():
    jsonld = [{"@type": "Recipe", "recipeInstructions": ["Mix", "Bake"]}]
    assert _toc_from_jsonld(jsonld) == ["Mix", "Bake"]


def test_toc_from_jsonld_recipe_step_dicts():
    jsonld = [{"@type": "HowTo", "step": [{"name": "Step one"}, {"text": "Step two"}]}]
    assert _toc_from_jsonld(jsonld) == ["Step one", "Step two"]


def test_toc_from_jsonld_ignores_article_headline():
    # An Article headline is a description, not a table of contents — it must not
    # surface as a bogus single-item toc (the reported bug).
    jsonld = [{"@type": "NewsArticle", "headline": "Big News"}]
    assert _toc_from_jsonld(jsonld) is None


def test_toc_from_jsonld_empty_returns_none():
    assert _toc_from_jsonld([{"@type": "Person", "name": "Bob"}]) is None


# --------------------------- title / description ---------------------------

def test_page_title_from_title_tag():
    assert _page_title(_soup("<title> Hello </title>")) == "Hello"


def test_page_title_falls_back_to_og_title():
    html = '<meta property="og:title" content="OG Title">'
    assert _page_title(_soup(html)) == "OG Title"


def test_page_title_none_when_absent():
    assert _page_title(_soup("<p>no title</p>")) is None


def test_page_description_meta_name():
    html = '<meta name="description" content="A page.">'
    assert _page_description(_soup(html)) == "A page."


def test_page_description_og_and_twitter_fallback():
    assert _page_description(_soup('<meta property="og:description" content="OG">')) == "OG"
    assert _page_description(_soup('<meta name="twitter:description" content="TW">')) == "TW"


def test_page_description_none_when_absent():
    assert _page_description(_soup("<p>x</p>")) is None


def test_page_description_meta_wins_over_jsonld():
    jsonld = [{"@type": "Article", "description": "from jsonld"}]
    html = '<meta name="description" content="from meta">'
    assert _page_description(_soup(html), jsonld) == "from meta"


def test_description_from_jsonld_prefers_description_field():
    jsonld = [{"@type": "Article", "headline": "Title", "description": "A summary."}]
    assert _description_from_jsonld(jsonld, title="Title") == "A summary."


def test_description_from_jsonld_headline_when_it_differs_from_title():
    # Wikipedia's pattern: no description field, short description in headline.
    jsonld = [{"@type": "Article", "name": "Python (programming language)",
               "headline": "general-purpose programming language"}]
    desc = _description_from_jsonld(jsonld, title="Python (programming language) - Wikipedia")
    assert desc == "general-purpose programming language"


def test_description_from_jsonld_skips_headline_equal_to_title():
    # A headline that merely restates the title is not a description.
    jsonld = [{"@type": "NewsArticle", "headline": "Big News"}]
    assert _description_from_jsonld(jsonld, title="Big News") is None


def test_page_description_falls_back_to_jsonld():
    jsonld = [{"@type": "Article", "name": "T", "headline": "the short description"}]
    # No meta tags at all → JSON-LD fallback supplies the description.
    assert _page_description(_soup("<p>x</p>"), jsonld, "T") == "the short description"


# --------------------------- table of contents ---------------------------

def test_table_of_contents_from_headings():
    outline = [{"level": 2, "text": "History"}, {"level": 2, "text": "Naming"}]
    assert _table_of_contents(outline, []) == ["History", "Naming"]


def test_table_of_contents_falls_back_to_recipe_steps():
    jsonld = [{"@type": "Recipe", "recipeInstructions": ["Mix", "Bake"]}]
    assert _table_of_contents([], jsonld) == ["Mix", "Bake"]


def test_table_of_contents_none_when_nothing():
    assert _table_of_contents([], [{"@type": "Person"}]) is None


# --------------------------- structured_from_html ---------------------------

def test_structured_from_html_combines_fields():
    html = """
    <html><head><title>My Page</title>
    <meta name="description" content="Desc">
    <script type="application/ld+json">{"@type":"Article","headline":"H"}</script>
    </head><body><h1>Heading</h1></body></html>
    """
    out = _structured_from_html(html, "https://example.com")
    assert out["url"] == "https://example.com"
    assert out["title"] == "My Page"
    assert out["description"] == "Desc"
    assert out["headings"][0] == {
        "level": 1,
        "text": "Heading",
        "anchor": "cite-heading",
    }
    assert out["jsonld"] == [{"@type": "Article", "headline": "H"}]
    # toc is the heading outline (the real table of contents), not the JSON-LD headline.
    assert out["toc"] == ["Heading"]


def test_structured_headings_preserve_source_fragment_and_citation_url():
    html = '<h2 id="Install-v2">Install</h2><h2>Usage</h2><h2>Usage</h2>'
    out = _structured_from_html(html, "https://example.com/guide?lang=en#old")
    assert out["headings"] == [
        {
            "level": 2,
            "text": "Install",
            "anchor": "Install-v2",
            "source_fragment": "Install-v2",
            "citation_url": "https://example.com/guide?lang=en#Install-v2",
        },
        {"level": 2, "text": "Usage", "anchor": "cite-usage"},
        {"level": 2, "text": "Usage", "anchor": "cite-usage-2"},
    ]


def test_structured_from_html_no_jsonld_is_none():
    out = _structured_from_html("<title>T</title>", "https://e.com")
    assert out["jsonld"] is None
    assert out["toc"] is None
    assert "images" not in out


def test_structured_from_html_reports_prominent_image_as_replacement():
    html = (
        '<article><figure><img src="/hero.jpg" alt="Sunset over water">'
        '<figcaption>Golden hour at the bay</figcaption></figure></article>'
    )
    out = _structured_from_html(html, "https://example.com/story")
    assert out["images"] == [{
        "replaces_image": True,
        "description": "Sunset over water — Caption: Golden hour at the bay",
        "description_source": "alt+caption",
        "url": "https://example.com/hero.jpg",
    }]
    assert "not visual analysis" in out["image_note"]


# ----------------------- structured_section_from_html -----------------------

_SECTIONED_HTML = """
<html><head><title>Doc</title></head><body>
<h1>Doc</h1>
<h2>History</h2><p>hist</p>
<h2>Implementations</h2><p>impl</p>
<h3>Reference</h3><p>ref</p>
<h3>Other</h3><p>other</p>
<h2>Naming</h2><p>name</p>
</body></html>
"""


def test_structured_section_scopes_to_subtree():
    # A section with its own subsections returns only that subtree, not the
    # whole page's headings (the reported bug).
    out, available = _structured_section_from_html(_SECTIONED_HTML, "u", "Implementations")
    assert available == []
    assert out["section"] == "Implementations"
    assert [h["text"] for h in out["headings"]] == ["Implementations", "Reference", "Other"]
    assert out["toc"] == ["Implementations", "Reference", "Other"]
    assert [h["anchor"] for h in out["headings"]] == [
        "cite-implementations", "cite-reference", "cite-other"
    ]


def test_structured_section_leaf_section_is_just_itself():
    out, _ = _structured_section_from_html(_SECTIONED_HTML, "u", "History")
    assert [h["text"] for h in out["headings"]] == ["History"]


def test_structured_section_not_found_returns_available():
    out, available = _structured_section_from_html(_SECTIONED_HTML, "u", "Nope")
    assert out is None
    assert "History" in available and "Implementations" in available


def test_structured_section_reports_only_images_in_that_section():
    html = (
        '<h2>First</h2><img src="first.jpg" alt="First image">'
        '<h2>Second</h2><img src="second.jpg" alt="Second image">'
        '<h2>Third</h2>'
    )
    out, _ = _structured_section_from_html(html, "https://example.com", "Second")
    assert [image["description"] for image in out["images"]] == ["Second image"]


# --------------------------- plain text ---------------------------

def test_plain_text_strips_scripts_and_styles():
    html = "<body><script>var x=1;</script><style>.a{}</style><p>Visible</p></body>"
    out = _plain_text_from_html(html)
    assert "Visible" in out
    assert "var x" not in out
    assert ".a{" not in out


def test_plain_text_prefers_article():
    html = "<body><nav>Menu</nav><article><p>Body text</p></article></body>"
    out = _plain_text_from_html(html)
    assert "Body text" in out


def test_plain_text_collapses_blank_lines():
    html = "<body><p>a</p>\n\n\n\n<p>b</p></body>"
    out = _plain_text_from_html(html)
    assert "\n\n\n" not in out


def test_plain_text_includes_heading_citation_anchor():
    out = _plain_text_from_html('<main><h2 id="facts">Facts</h2><p>Body.</p></main>')
    assert "Facts {#facts}" in out


def test_plain_text_keeps_image_marker_at_original_location():
    html = (
        '<main><p>Before.</p><img src="chart.png" alt="Quarterly sales chart">'
        '<p>After.</p></main>'
    )
    out = _plain_text_from_html(html, "https://example.com/report")
    assert out.index("Before.") < out.index("[Image at this location:") < out.index("After.")
    assert "Quarterly sales chart" in out


# --------------------------- markdown ---------------------------

def test_markdown_keeps_headings_and_resolves_links():
    html = (
        '<body><article><h1>Title</h1>'
        '<p>See <a href="/page">link</a>.</p></article></body>'
    )
    out = _markdown_from_html(html, "https://example.com/base/")
    assert "# Title" in out
    assert "https://example.com/page" in out
    assert "# Title {#cite-title}" in out


def test_markdown_preserves_source_heading_id_and_generates_missing_anchor():
    html = '<main><h1 id="intro">Introduction</h1><h2>Details &amp; Usage</h2></main>'
    out = _markdown_from_html(html, "https://example.com/guide")
    assert "# Introduction {#intro}" in out
    assert "## Details & Usage {#cite-details-usage}" in out


def test_markdown_drops_unfollowable_links_keeping_text():
    html = '<body><article><p><a href="#frag">anchor</a> text</p></article></body>'
    out = _markdown_from_html(html, "https://example.com")
    assert "anchor" in out
    assert "#frag" not in out


def test_markdown_strips_nav_and_replaces_content_image():
    html = (
        '<body><nav>NavMenu<img src="logo.png" alt="Site logo"></nav>'
        '<article><p>Content</p><img src="x.png" alt="Article diagram"></article></body>'
    )
    out = _markdown_from_html(html, "https://example.com")
    assert "Content" in out
    assert "NavMenu" not in out
    assert "Site logo" not in out
    assert "[Image at this location: Article diagram]" in out
    assert "x.png" not in out


def test_markdown_folds_figure_caption_into_image_marker_without_duplication():
    html = (
        '<article><p>Before.</p><figure><img src="hero.jpg" alt="A lighthouse">'
        '<figcaption>Storm waves surround the lighthouse</figcaption></figure>'
        '<p>After.</p></article>'
    )
    out = _markdown_from_html(html, "https://example.com/story")
    marker = (
        "[Image at this location: A lighthouse — Caption: Storm waves surround "
        "the lighthouse]"
    )
    assert marker in out
    assert out.count("Storm waves surround the lighthouse") == 1
    assert out.index("Before.") < out.index(marker) < out.index("After.")


def test_markdown_skips_image_detached_with_consumed_figure_caption():
    html = (
        '<article><figure><img src="hero.jpg" alt="Main image">'
        '<figcaption>Caption text <img src="badge.jpg" alt="Badge"></figcaption>'
        '</figure><p>After.</p></article>'
    )
    out = _markdown_from_html(html, "https://example.com/story")
    assert "[Image at this location: Main image — Caption: Caption text]" in out
    assert "Badge" not in out
    assert "After." in out


def test_markdown_uses_open_graph_image_alt_when_img_alt_is_missing():
    html = (
        '<head><meta property="og:image" content="https://cdn.example/hero.jpg">'
        '<meta property="og:image:alt" content="Mars rover beside a crater"></head>'
        '<body><main><img src="https://cdn.example/hero.jpg"></main></body>'
    )
    out = _markdown_from_html(html, "https://example.com/story")
    assert "[Image at this location: Mars rover beside a crater]" in out


def test_markdown_skips_small_icon_even_with_alt_text():
    html = (
        '<main><img class="icon" src="settings.png" alt="Settings" '
        'width="32" height="32"><p>Article text.</p></main>'
    )
    out = _markdown_from_html(html, "https://example.com")
    assert "Article text." in out
    assert "[Image" not in out


def test_markdown_caps_image_placeholders():
    html = "<article>" + "".join(
        f'<img src="{i}.jpg" alt="Image {i}">' for i in range(3)
    ) + "</article>"
    out = _markdown_from_html(html, "https://example.com", max_images=2)
    assert out.count("[Image at this location:") == 2


def test_standalone_svg_uses_embedded_title_and_description():
    svg = "<svg><title>Transit map</title><desc>Routes through downtown</desc></svg>"
    description, source = _standalone_image_description(svg, None)
    assert description == "Transit map — Routes through downtown"
    assert source == "embedded SVG title+description"


# --------------------------- followable references ---------------------------

# A [1]-style citation marker links to a footnote that holds the real source URL.
_CITED_HTML = (
    '<body><article>'
    '<p>Claim<sup class="reference"><a href="#cite_note-1">[1]</a></sup> and a '
    'note<sup class="reference"><a href="#cite_note-2">[2]</a></sup>.</p>'
    '<ol class="references">'
    '<li id="cite_note-1"><a rel="nofollow" class="external" href="https://src.example/doc">Doc</a></li>'
    '<li id="cite_note-2">Plain explanatory note, no link.</li>'
    '</ol></article></body>'
)


def test_markdown_resolves_citation_marker_to_source_url():
    out = _markdown_from_html(_CITED_HTML, "https://en.wikipedia.org/wiki/X")
    # The [1] marker now points at the footnote's external source URL.
    assert "https://src.example/doc" in out
    # A footnote with no external link stays plain text, not a dangling anchor.
    assert "#cite_note-2" not in out


def test_citation_resolution_skips_internal_author_link_for_external_source():
    html = (
        '<article><p>Claim<sup class="reference">'
        '<a href="#cite_note-1">[1]</a></sup>.</p>'
        '<ol><li id="cite_note-1">'
        '<a href="/wiki/Author">Author</a> '
        '<a class="external" href="https://doi.org/10.1000/example">Paper</a>'
        '</li></ol></article>'
    )
    out = _markdown_from_html(html, "https://en.wikipedia.org/wiki/Example")
    assert "[[1]](https://doi.org/10.1000/example)" in out
    assert "[[1]](https://en.wikipedia.org/wiki/Author)" not in out


def test_markdown_preserves_ordinary_fragment_link_without_hijacking_it():
    html = (
        '<article><p><a href="#details">Jump to details</a></p>'
        '<section id="details"><h2>Details</h2>'
        '<p><a href="https://unrelated.example/first">External</a></p>'
        '</section></article>'
    )
    out = _markdown_from_html(html, "https://docs.example/page")
    assert "[Jump to details](https://docs.example/page#details)" in out
    assert "[Jump to details](https://unrelated.example/first)" not in out


def test_find_section_inlines_reference_urls():
    html = (
        '<body><h2>Background</h2>'
        '<p>Fact<sup class="reference"><a href="#cite_note-9">[9]</a></sup>.</p>'
        '<h2>References</h2>'
        '<ol><li id="cite_note-9"><a href="https://src.example/ref9">Ref Nine</a></li></ol>'
        '</body>'
    )
    sec = _find_section(_soup(html), "Background", "https://en.wikipedia.org/wiki/X")
    # The citation URL is inlined into the plain-text section so it's followable.
    assert "https://src.example/ref9" in sec["text"]


# --------------------------- heading normalization ---------------------------

def test_norm_heading_lowercases_and_strips_punctuation():
    assert _norm_heading("  ## Hello, World ¶ ") == "hello, world"
    assert _norm_heading("Foo Bar") == "foo bar"


def test_norm_heading_collapses_whitespace():
    assert _norm_heading("a    b\tc") == "a b c"


# --------------------------- find_section ---------------------------

SECTION_HTML = """
<body>
  <h2>Introduction</h2>
  <p>Intro paragraph.</p>
  <h2>Methods</h2>
  <p>First method.</p>
  <p>Second method.</p>
  <h3>Subsection</h3>
  <p>Sub detail.</p>
  <h2>Results</h2>
  <p>Results paragraph.</p>
</body>
"""


def test_find_section_exact_match_collects_until_next_equal_heading():
    out = _find_section(_soup(SECTION_HTML), "Methods")
    assert out is not None
    assert out["matched_heading"] == "Methods"
    assert out["level"] == 2
    assert "First method." in out["text"]
    assert "Second method." in out["text"]
    assert "Sub detail." in out["text"]  # nested h3 is included
    assert "Results paragraph." not in out["text"]  # next h2 stops it
    assert out["anchor"] == "cite-methods"
    assert "## Subsection {#cite-subsection}" in out["text"]
    assert out["next_heading"] == "Results"
    assert out["next_heading_anchor"] == "cite-results"


def test_find_section_does_not_duplicate_nested_text_blocks():
    html = """
    <h2>Details</h2>
    <ul><li><p>List paragraph.</p></li></ul>
    <blockquote><p>Quoted paragraph.</p></blockquote>
    <pre><code>example()</code></pre>
    <table><tr><td><p>Table cell.</p></td></tr></table>
    <h2>Next</h2>
    """
    out = _find_section(_soup(html), "Details")
    for expected in ("List paragraph.", "Quoted paragraph.", "example()", "Table cell."):
        assert out["text"].count(expected) == 1


def test_find_section_uses_heading_permalink_as_source_fragment():
    html = (
        '<section id="performance-notes">'
        '<h2>Performance Notes<a class="headerlink" '
        'href="#performance-notes" title="Link to this heading">¶</a></h2>'
        '<p>Details.</p></section><h2>Next</h2>'
    )
    out = _find_section(
        _soup(html), "Performance Notes", "https://docs.example/page"
    )
    assert out["matched_heading"] == "Performance Notes"
    assert out["anchor"] == "performance-notes"
    assert out["source_fragment"] == "performance-notes"
    assert out["citation_url"] == "https://docs.example/page#performance-notes"

    rendered = _markdown_from_html(html, "https://docs.example/page")
    assert "## Performance Notes {#performance-notes}" in rendered
    assert "¶" not in rendered


def test_heading_anchor_link_with_meaningful_text_is_preserved():
    html = (
        '<section id="guide"><h2><a class="anchor" href="#guide">Guide</a></h2>'
        '<p>Body.</p></section>'
    )
    out = _find_section(_soup(html), "Guide", "https://docs.example/page")
    assert out["matched_heading"] == "Guide"
    assert out["anchor"] == "guide"

    rendered = _markdown_from_html(html, "https://docs.example/page")
    assert "Guide" in rendered
    assert "{#guide}" in rendered


def test_find_section_preserves_source_fragment_citation_url():
    html = '<h2 id="api">API Reference</h2><p>Methods.</p><h2>Next</h2>'
    out = _find_section(_soup(html), "API Reference", "https://example.com/docs")
    assert out["anchor"] == "api"
    assert out["source_fragment"] == "api"
    assert out["citation_url"] == "https://example.com/docs#api"


def test_find_section_fuzzy_match():
    out = _find_section(_soup(SECTION_HTML), "method")
    assert out is not None
    assert out["matched_heading"] == "Methods"


def test_find_section_not_found_returns_none():
    assert _find_section(_soup(SECTION_HTML), "Nonexistent Heading") is None


def test_find_section_empty_query_returns_none():
    assert _find_section(_soup(SECTION_HTML), "") is None


def test_find_section_no_headings_returns_none():
    assert _find_section(_soup("<p>no headings here</p>"), "anything") is None


def test_deeply_nested_jsonld_does_not_raise_recursion_error():
    """#20: Deeply nested JSON-LD arrays (~1,500 deep) must not crash with RecursionError."""
    depth = 1500
    raw = ("[" * depth) + '{"@type":"Article","description":"deep"}' + ("]" * depth)
    html = (
        f'<html><head><script type="application/ld+json">{raw}</script></head>'
        "<body><article><h1>Title</h1><p>Body text.</p></article></body></html>"
    )
    out = _structured_from_html(html, "https://example.com/deep")
    assert out["url"] == "https://example.com/deep"
    assert _markdown_from_html(html, "https://example.com/deep")


def test_heading_text_ignores_comments_and_hidden_tags():
    """#21: Comments and <script>/<style>/<noscript>/<template>/<svg> inside headings are skipped."""
    html = (
        "<html><body><article>"
        "<h2><!-- react-text: 1 -->Overview<!-- /react-text -->"
        "<script>var hidden=1;</script>"
        "<style>.x{color:red}</style>"
        "<noscript>No JS</noscript>"
        "<template>Template Text</template>"
        "<svg><title>Icon Title</title></svg>"
        "</h2>"
        "<p>Section body.</p>"
        "</article></body></html>"
    )
    soup = _soup(html)
    outline = _headings_outline(soup, base_url="https://example.com/page")
    assert outline[0]["text"] == "Overview"
    section = _find_section(soup, "Overview", "https://example.com/page")
    assert section is not None
    assert section["matched_heading"] == "Overview"


def test_markdown_resolves_citations_targeting_aside_or_footer_footnotes():
    """#22: Footnote id_map must resolve citations inside <aside>/<footer> before decomposing them."""
    html = (
        "<html><body>"
        "<article><p>A verified fact<a class='citation' href='#fn-1'>[1]</a>.</p></article>"
        "<aside><ol><li id='fn-1'><a href='https://source.example/paper'>Source Paper</a></li></ol></aside>"
        "<footer><ol><li id='fn-2'><a href='https://other.example/doc'>Footer Ref</a></li></ol></footer>"
        "</body></html>"
    )
    md = _markdown_from_html(html, "https://news.example/article")
    assert "https://source.example/paper" in md
    assert "Source Paper" not in md  # aside was still removed from body

    html_footer = (
        "<html><body>"
        "<article><p>Second fact<a class='citation' href='#fn-2'>[2]</a>.</p></article>"
        "<footer><ol><li id='fn-2'><a href='https://other.example/doc'>Footer Ref</a></li></ol></footer>"
        "</body></html>"
    )
    md_footer = _markdown_from_html(html_footer, "https://news.example/article")
    assert "https://other.example/doc" in md_footer


def test_noscript_and_template_images_are_ignored_before_image_replacement():
    """#22: Lazy-loaded <noscript>/<img> fallbacks must not duplicate images or consume max_images."""
    html = (
        "<html><body><article>"
        "<figure>"
        '<img src="https://example.com/hero.jpg" alt="Hero photo" width="800" height="600">'
        '<noscript><img src="https://example.com/hero.jpg" alt="Hero photo" width="800" height="600"></noscript>'
        '<template><img src="https://example.com/tpl.jpg" alt="Template photo" width="800" height="600"></template>'
        "</figure>"
        '<figure><img src="https://example.com/second.jpg" alt="Second photo" width="800" height="600"></figure>'
        "</article></body></html>"
    )
    md = _markdown_from_html(html, "https://example.com/post", max_images=2)
    assert md.count("Hero photo") == 1
    assert "Second photo" in md
    assert "Template photo" not in md


def test_find_section_stays_within_article_and_deduplicates_div_sections():
    """#22: Last section stops at </article> and <div>-based sections don't duplicate nested text."""
    html = (
        "<html><body>"
        "<article>"
        "<h2>Pricing</h2>"
        "<div class='pricing'>"
        "  <div class='tier'><span>Basic</span> <strong>$10/mo</strong></div>"
        "  <div class='tier'><span>Pro</span> <strong>$30/mo</strong></div>"
        "</div>"
        "</article>"
        "<aside><h2>Related Links</h2><p>Sidebar advertisement text</p></aside>"
        "<footer><p>Copyright footer text</p></footer>"
        "</body></html>"
    )
    out = _find_section(_soup(html), "Pricing", "https://example.com/pricing")
    assert out is not None
    assert out["text"] == "Basic $10/mo\n\nPro $30/mo"
    assert "Sidebar advertisement" not in out["text"]
    assert "Copyright footer" not in out["text"]
    assert out["next_heading"] is None


def test_web_extract_rejects_uppercase_and_non_http_schemes():
    """#36: Case-insensitive javascript:/data:/mailto:/file: rejection across links and images."""
    from tools.web_extract import _external_href, _image_src

    base = "https://example.com/page"
    for bad in (
        "JAVASCRIPT:alert(1)",
        "JavaScript:void(0)",
        "DATA:text/html,<script>",
        "MAILTO:a@b.com",
        "file:///etc/passwd",
        "vbscript:msgbox(1)",
    ):
        assert _external_href(bad, base) is None
    assert _external_href("HTTPS://other.example/doc", base) == "https://other.example/doc"

    img_soup = _soup('<img src="DATA:image/png;base64,AAA"><img src="JAVASCRIPT:x">')
    for img in img_soup.find_all("img"):
        assert _image_src(img, base) is None

    md = _markdown_from_html(
        '<article><p><a href="JAVASCRIPT:alert(1)">Click</a> and '
        '<a href="file:///etc/passwd">Secret</a> and '
        '<a href="/real">Real</a></p></article>',
        base,
    )
    assert "JAVASCRIPT:" not in md
    assert "file://" not in md
    assert "Click" in md
    assert "Secret" in md
    assert "https://example.com/real" in md


def test_page_title_handles_whitespace_comments_and_blank_fallback():
    """#37: _page_title collapses multiline whitespace, ignores comments, and falls back on blank <title>."""
    from bs4 import BeautifulSoup, Comment

    assert _page_title(_soup("<title>  Hello\n   World  </title>")) == "Hello World"
    blank_title = _soup(
        '<title>   \n  </title><meta property="og:title" content="  OG\n  Fallback  ">'
    )
    assert _page_title(blank_title) == "OG Fallback"

    doc = BeautifulSoup("<title>Foo </title>", "lxml")
    doc.title.append(Comment("ignored"))
    doc.title.append(" Bar")
    assert _page_title(doc) == "Foo Bar"


def test_heading_anchor_records_avoids_dash_2_collisions():
    """#37: Duplicate headings alongside a 'Heading 2' sibling must produce strictly unique anchors."""
    from tools.web_extract import _heading_anchor_records

    html = "<html><body><h2>Foo</h2><h2>Foo 2</h2><h2>Foo</h2><h2>Foo 2</h2></body></html>"
    records = _heading_anchor_records(_soup(html), "https://example.com/doc")
    anchors = [rec["anchor"] for rec in records.values()]
    assert len(anchors) == 4
    assert len(set(anchors)) == 4


def test_section_walks_never_hash_or_compare_tags(monkeypatch):
    """bs4 Tag.__hash__ serializes the subtree and __eq__ compares subtrees, so
    set/`in`-based ancestry checks made section lookups on large pages (e.g. a
    1 MB Wikipedia article) take minutes. Ancestry must use identity only."""
    from bs4 import Tag

    def boom(self, *args):
        raise AssertionError("section walk hashed or compared a Tag by value")

    html = (
        "<html><body><nav><h2>Menu</h2><p>nav</p></nav><main><article>"
        "<h1>Doc</h1><h2>History</h2><div><p>Alpha <b>bold</b>.</p>"
        "<img src='/a.png' alt='Diagram' width='400' height='300'></div>"
        "<aside><p>aside</p></aside><h3>Sub</h3><p>Beta.</p>"
        "<h2>Other</h2><p>Gamma.</p></article></main>"
        "<footer><p>foot</p></footer></body></html>"
    )
    monkeypatch.setattr(Tag, "__hash__", boom)
    monkeypatch.setattr(Tag, "__eq__", boom)
    out, _available = _structured_section_from_html(html, "https://example.com/", "History")
    assert out["section"] == "History"
    sec = _find_section(BeautifulSoup(html, "html.parser"), "History", "https://example.com/")
    assert sec is not None
    assert "Alpha" in sec["text"] and "Gamma" not in sec["text"]
