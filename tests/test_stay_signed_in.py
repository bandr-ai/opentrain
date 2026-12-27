"""Opening the app starts a signed-in browser's time again, so a browser in use is never signed out."""
import time
from http.cookies import SimpleCookie

from test_sealed_view import _person, _request, _sign_in

from opentrain.server import app
from opentrain.server.app import COOKIE, PERSON_COOKIE


def _set_by(response) -> dict[str, str]:
    jar: SimpleCookie = SimpleCookie()
    for h in response.headers.get_all("Set-Cookie") or []:
        jar.load(h)
    return {k: v.value for k, v in jar.items() if k in (COOKIE, PERSON_COOKIE)}


def test_opening_the_app_renews_a_sign_in_about_to_end(live, monkeypatch):
    ttl = app.COOKIE_TTL
    monkeypatch.setattr(app, "COOKIE_TTL", 60)
    old = _person(live)
    monkeypatch.setattr(app, "COOKIE_TTL", ttl)
    new = _set_by(_request(live, "/", cookies=old)[2])
    assert set(new) == {COOKIE, PERSON_COOKIE}
    for value in new.values():
        assert int(value.split(".")[0]) > time.time() + ttl - 60
    assert _request(live, "/api/sealed", cookies=new)[1] == {"person": True}


def test_renewing_never_signs_a_browser_in_or_makes_it_the_persons(live, monkeypatch):
    assert _set_by(_request(live, "/")[2]) == {}
    assert _set_by(_request(live, "/", password=live.password)[2]) == {}
    paired = _sign_in(live, live.client(live.proj).post("/api/pair")["url"] + "?next=/")
    assert set(_set_by(_request(live, "/", cookies=paired)[2])) == {COOKIE}
    monkeypatch.setattr(app, "COOKIE_TTL", -60)
    assert _set_by(_request(live, "/", cookies=_person(live))[2]) == {}  # already over: the link again
