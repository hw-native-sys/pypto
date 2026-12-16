# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""MkDocs build hooks for the PyPTO documentation site.

The docs deliberately link to source files outside ``docs/`` — ``python/pypto/**``,
``include/pypto/**``, ``examples/**``, ``.claude/rules/**`` — using repo-relative
paths, so a reader browsing the repository on GitHub can click straight through to
the code. MkDocs cannot resolve those targets (they are not documentation pages),
and ``mkdocs build --strict`` turns each one into a build failure.

This hook rewrites exactly those links to absolute GitHub blob URLs while the site
is being built. The markdown on disk is untouched, so it stays the single source of
truth and stays clickable on GitHub.

See https://www.mkdocs.org/user-guide/configuration/#hooks for the hook protocol.
"""

import os
import posixpath
import re
from functools import lru_cache
from html.parser import HTMLParser
from pathlib import Path
from typing import Any, NamedTuple

from jinja2 import ChoiceLoader, DictLoader, Environment, FileSystemLoader, PrefixLoader
from markdown.extensions.toc import slugify_unicode
from mkdocs.structure.nav import Navigation
from mkdocs.utils import get_relative_url

# Matches inline markdown links and images: `[label](target)` / `![alt](target)`,
# with an optional `"title"` after the target. Group 3 is the target.
_LINK = re.compile(r'(!?)\[([^\]]*)\]\(([^)\s]+)((?:\s+"[^"]*")?)\)')

# Matches a reference-style link definition on its own line: `[label]: target`,
# optionally followed by a title. MkDocs resolves these exactly like inline links,
# so a definition escaping `docs/` fails `--strict` just the same. Group 2 is the
# target.
_REF_DEF = re.compile(r"^(\s{0,3}\[[^\]]+\]:[ \t]+)(\S+)([ \t]*.*)$", re.MULTILINE)

_REPO_URL = "https://github.com/hw-native-sys/pypto"

# Ref the rewritten links point at. CI sets DOCS_REF -- `main` on a push, the
# commit SHA on a pull request, where a newly added source file does not exist on
# main yet and a `blob/main` link would 404. A local build falls back to main.
_REF = os.environ.get("DOCS_REF", "main")

# Fenced code blocks must not be rewritten — a link inside an example is content,
# not navigation.
_FENCE = re.compile(r"^(\s*)(```+|~~~+)", re.MULTILINE)


def _is_repo_relative(target: str) -> bool:
    """Return True for a relative path that is not a URL, anchor, or template var."""
    if not target or target.startswith(("#", "/", "<", "{")):
        return False
    return "://" not in target and not target.startswith("mailto:")


def _split_fragment(target: str) -> tuple[str, str]:
    path, sep, fragment = target.partition("#")
    return path, sep + fragment


def _repo_url(repo_path: str, was_directory: bool) -> str:
    """Build the GitHub URL for a repo-relative path.

    GitHub serves directories under `tree/` and files under `blob/`; a `blob/` URL
    for a directory 404s. A trailing slash in the source link is the signal, the
    same heuristic the runtime's docs hook uses -- the alternative, stat-ing the
    path, would make the build depend on the working tree's layout.
    """
    kind = "tree" if was_directory else "blob"
    return f"{_REPO_URL}/{kind}/{_REF}/{repo_path}"


def _code_spans(markdown: str) -> list[tuple[int, int]]:
    """Return (start, end) offsets of fenced code blocks, so they can be skipped."""
    spans: list[tuple[int, int]] = []
    open_at: int | None = None
    for match in _FENCE.finditer(markdown):
        if open_at is None:
            open_at = match.start()
        else:
            spans.append((open_at, match.end()))
            open_at = None
    if open_at is not None:
        spans.append((open_at, len(markdown)))
    return spans


def on_config(config: Any) -> None:
    """Keep Chinese text in heading IDs so section links match the Markdown."""
    config.mdx_configs["toc"]["slugify"] = slugify_unicode


def on_page_markdown(markdown: str, page: Any, config: Any, files: Any) -> str:
    """Rewrite repo-relative links that point outside ``docs/`` into GitHub URLs.

    Args:
        markdown: Raw markdown source of the page.
        page: The page being rendered; ``page.file.src_uri`` locates it in ``docs/``.
        config: The MkDocs config (unused).
        files: The collection of documentation files (unused).

    Returns:
        The markdown with out-of-``docs/`` links replaced by absolute GitHub URLs.
    """
    del config, files  # part of the hook signature, not needed here

    # Directory of this page relative to `docs/`, e.g. `en/dev/passes`.
    page_dir = posixpath.dirname(page.file.src_uri)
    skip = _code_spans(markdown)

    def escaped_url(target: str) -> str | None:
        """Return the GitHub URL for a target that leaves `docs/`, else None."""
        if not _is_repo_relative(target):
            return None
        path, fragment = _split_fragment(target)
        if not path:
            return None
        # Resolve the target against the repo root. Anything still under `docs/`
        # is a documentation page and MkDocs resolves it itself; anything else
        # escaped the docs tree and needs an absolute URL to survive `--strict`.
        repo_path = posixpath.normpath(posixpath.join("docs", page_dir, path))
        if repo_path.startswith("docs/") or repo_path == "docs":
            return None
        if repo_path.startswith("../"):  # escaped the repository itself — leave it
            return None
        return _repo_url(repo_path, path.endswith("/")) + fragment

    def rewrite_link(match: re.Match[str]) -> str:
        if any(start <= match.start() < end for start, end in skip):
            return match.group(0)

        bang, label, target, title = match.groups()
        # Images are left alone: a `blob/` URL renders as an HTML page, not an
        # image, so rewriting one would silently produce a broken image. Every
        # image in the docs lives under `docs/assets/`; if one ever points outside
        # `docs/`, `--strict` should surface it rather than this hook hiding it.
        if bang:
            return match.group(0)
        url = escaped_url(target)
        return match.group(0) if url is None else f"[{label}]({url}{title})"

    def rewrite_ref_def(match: re.Match[str]) -> str:
        if any(start <= match.start() < end for start, end in skip):
            return match.group(0)

        prefix, target, suffix = match.groups()
        url = escaped_url(target)
        return match.group(0) if url is None else f"{prefix}{url}{suffix}"

    markdown = _LINK.sub(rewrite_link, markdown)
    return _REF_DEF.sub(rewrite_ref_def, markdown)


class _Topic(NamedTuple):
    label: str
    href: str
    kind: str


class _MapReader(HTMLParser):
    """Read each chapter's links in order from the localized architecture map."""

    def __init__(self) -> None:
        super().__init__()
        self.chapters: list[list[_Topic]] = []
        self.depth = 0
        self.kind = ""
        self.href = ""
        self.label = ""

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag == "div":
            classes = (dict(attrs).get("class") or "").split()
            if "pt-stage" in classes:
                self.chapters.append([])
                self.kind = "chapter"
            elif not self.depth:
                return
            elif "pt-group" in classes or "pt-lane" in classes:
                self.kind = "group"
            elif "pt-artifact" in classes:
                self.kind = "output"
            self.depth += 1
        elif self.depth and tag == "a":
            self.href = dict(attrs).get("href") or ""
            self.label = ""

    def handle_data(self, data: str) -> None:
        if self.href:
            self.label += data

    def handle_endtag(self, tag: str) -> None:
        if tag == "div" and self.depth:
            self.depth -= 1
        elif tag == "a" and self.href:
            self.chapters[-1].append(_Topic(self.label.strip(), self.href, self.kind))
            self.href = ""
            if self.kind != "output":
                self.kind = "topic"


@lru_cache(maxsize=2)
def _chapter_links(home_html: str) -> dict[str, list[_Topic]]:
    """Use each stage's overview URL as its key, independent of display order."""
    reader = _MapReader()
    reader.feed(home_html)
    reader.close()
    return {items[0].href: items for items in reader.chapters}


def on_page_context(context: dict, page: Any, config: Any, nav: Navigation) -> dict:
    """Keep one menu per chapter, including links to multiple headings on the same page."""
    if not page.ancestors or not nav.homepage or not nav.homepage.content:
        return context
    section = page.ancestors[-1]
    overview = get_relative_url(section.children[0].url, nav.homepage.url)
    topics = _chapter_links(nav.homepage.content)[overview]
    paths = {topic.href for topic in topics}
    # Keep pages not featured on the map accessible under their original group.
    extra = []
    for group in section.children:
        if group.is_section:
            pages = [p for p in group.children if get_relative_url(p.url, nav.homepage.url) not in paths]
            if pages:
                extra.append((group.title, pages))
    context.update(
        chapter_sections=[item for item in nav.items if item.is_section],
        chapter=section,
        chapter_topics=topics[1:],
        chapter_extra=extra,
        chapter_path=get_relative_url(page.url, nav.homepage.url),
    )
    return context


def on_env(env: Environment, **kwargs: Any) -> Environment:
    """Load the chapter sidebar and add a locale-relative link to the architecture map."""
    shared = env.loader
    header_links = """
        {% if nav and nav.homepage %}
          <a class="pypto-docs-home" href="{{ nav.homepage.url | url }}">
            {{ nav.homepage.title | e }}
          </a>
        {% endif %}
        {% include "shared/partials/project-switcher.html" %}
    """
    env.loader = ChoiceLoader(
        [
            FileSystemLoader(Path(__file__).parent / "docs_templates"),
            DictLoader({"partials/project-switcher.html": header_links}),
            PrefixLoader({"shared": shared}),
            shared,
        ]
    )
    return env
