import pytest

from coding_agent.browser_verify import validate_local_url


@pytest.mark.parametrize(
    "url", ["http://localhost:3000", "http://127.0.0.1:8080", "http://[::1]:8000"]
)
def test_browser_accepts_loopback_urls(url):
    assert validate_local_url(url) == url


@pytest.mark.parametrize("url", ["https://example.com", "file:///etc/passwd", "ftp://localhost"])
def test_browser_rejects_non_local_urls(url):
    with pytest.raises(ValueError):
        validate_local_url(url)
