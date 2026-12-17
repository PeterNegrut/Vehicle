"""The whole sandbox journey in a real browser, checked against the Python engine.

Needs Playwright and an installed Chrome:
  uv run --no-project --with playwright,pytest,numpy==2.4.4,scipy==1.15.3 pytest tests/browser
Set SHOTS=folder to keep screenshots.
"""
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

pw = pytest.importorskip("playwright.sync_api")
expect = pw.expect
ROOT = Path(__file__).parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from signal_seeker.engine import run_episode
from signal_seeker.planners import make_planner
from signal_seeker.spec import Scenario
from signal_seeker.world import World

WIDE, NARROW = dict(width=1360, height=860), dict(width=360, height=740)


@pytest.fixture(scope="session")
def url():
    p = subprocess.Popen([sys.executable, "-m", "sandbox", "--port", "0", "--no-browser"], cwd=ROOT, stdout=subprocess.PIPE, text=True)
    yield re.search(r"http://\S+", p.stdout.readline()).group()
    p.kill()


@pytest.fixture(scope="session")
def chrome():
    with pw.sync_playwright() as p:
        b = p.chromium.launch(channel="chrome")
        yield b
        b.close()


@pytest.fixture
def open_page(chrome, url):
    made, errors = [], []

    def make(size=WIDE, **options):
        c = chrome.new_context(viewport=size, reduced_motion="reduce", **options)
        made.append(c)
        page = c.new_page()
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)
        page.goto(url)
        expect(page.locator("#reach")).to_contain_text("Dashed ring")
        return page

    make.errors = errors
    yield make
    for c in made:
        c.close()
    assert not errors


def shot(page, name, full=True):
    if folder := os.environ.get("SHOTS"):
        page.screenshot(path=f"{folder}/{name}.png", full_page=full)


def drag(page, pin, x, y, room=20):
    """Drag a pin to x, y in metres with the mouse."""
    box, at = page.locator("#room").bounding_box(), page.locator(pin).bounding_box()
    page.mouse.move(at["x"] + at["width"] / 2, at["y"] + at["height"] / 2)
    page.mouse.down()
    page.mouse.move(box["x"] + box["width"] / 2, box["y"] + box["height"] / 2, steps=4)
    page.mouse.move(box["x"] + x / room * box["width"], box["y"] + (1 - y / room) * box["height"], steps=4)
    page.mouse.up()


def race(page):
    page.locator("#run").click()
    expect(page.locator("#run")).to_be_visible(timeout=90_000)
    expect(page.locator("#show")).to_be_visible()


def until(page, test):
    """Like wait_for_function, which the page's security policy blocks."""
    for _ in range(500):
        if page.evaluate(test):
            return
        page.wait_for_timeout(20)
    raise AssertionError(test)


def level(page, text):
    page.locator("#levels label", has_text=re.compile(f"^{re.escape(text)}$")).click()


def setting(page, name, value):
    page.locator(name).fill(str(value))


def engine(room, sigma, strength, light, start, seed, planner, threshold):
    sc = Scenario(room=float(room), sigma=float(sigma))
    w = World(np.array(light, float), float(strength), 10.0, World.generate(sc, seed).noise, sc.sigma)
    return run_episode(sc, make_planner(planner), seed, world=w, start=start, threshold=threshold)


def test_drag_run_inspect_and_replay(open_page):
    page = open_page()
    shot(page, "1_open")
    drag(page, "#light", 17, 15)
    drag(page, "#start", 4, 5)
    where = page.locator("#where").inner_text()
    light, start = ([float(v) for v in part.split(", ")] for part in re.findall(r"at (\d+\.\d, \d+\.\d)", where))
    assert abs(light[0] - 17) < .2 and abs(light[1] - 15) < .2 and abs(start[0] - 4) < .2 and abs(start[1] - 5) < .2
    page.locator("#a").select_option("thompson_hold20")
    page.locator("#b").select_option("info_gain")
    setting(page, "#sigma", 4)
    race(page)
    shot(page, "2_result")
    e = {s: engine(20, 4, 100, light, start, 9046, p, .99) for s, p in (("a", "thompson_hold20"), ("b", "info_gain"))}

    # The verdict and the comparison table say what the engine says, at every threshold.
    for s in "ab":
        words = {"success": f"found the light after {e[s].readings} readings", "wrong_declaration": "chose the wrong spot", "budget_exhausted": "ran out"}
        expect(page.locator("#verdict")).to_contain_text(f"{s.upper()} {words[e[s].outcome]}")
    for row, t in enumerate((.9, .95, .975, .99, .999)):
        cells = page.locator("#compare tbody tr").nth(row).locator("td").all_inner_texts()
        for k, p in enumerate(("thompson_hold20", "info_gain")):
            d = engine(20, 4, 100, light, start, 9046, p, t)
            assert int(cells[3 * k + 1]) == d.readings and float(cells[3 * k + 2].split()[0]) == pytest.approx(d.travel)
            assert cells[3 * k].startswith({"success": "Found", "wrong_declaration": "Wrong", "budget_exhausted": "Ran"}[d.outcome])

    # Step through: every highlighted choice is the engine's action.
    names = ["E", "NE", "N", "NW", "W", "SW", "S", "SE", "Wait"]
    expect(page.locator("#count")).to_have_text(f"Reading 1 of {max(x.readings for x in e.values())}")
    for i in range(8):
        for s in "ab":
            assert page.locator(f"#rose{s} .on").inner_text().split("\n")[0] == names[e[s].actions[i]]
            assert len(page.locator(f"#why{s}").inner_text()) > 20
        page.locator("#next").click()
    page.locator("#back").click()
    expect(page.locator("#count")).to_contain_text("Reading 8 of")

    # First difference.
    f = next(i for i, (x, y) in enumerate(zip(e["a"].actions, e["b"].actions)) if x != y)
    page.locator("#jump").click()
    expect(page.locator("#count")).to_contain_text(f"Reading {f + 1} of")
    expect(page.locator("#fork")).to_contain_text(f"After reading {f + 1}, A")

    # Scrub, play, pause.
    page.locator("#t").fill("20")
    expect(page.locator("#count")).to_contain_text("Reading 21 of")
    page.locator("#speed").select_option("30")
    page.locator("#play").click()
    expect(page.locator("#play")).to_have_text("Pause")
    until(page, "+document.getElementById('t').value > 24")
    page.locator("#play").click()
    held = page.locator("#count").inner_text()
    page.wait_for_timeout(250)
    assert page.locator("#count").inner_text() == held
    page.locator("#play").click()
    expect(page.locator("#play")).to_have_text("Play", timeout=20_000)  # stops by itself
    last = max(x.readings for x in e.values())
    expect(page.locator("#count")).to_have_text(f"Reading {last} of {last}")
    expect(page.locator("#whya")).to_contain_text(re.compile("declares|Out of readings"))
    shot(page, "3_end")

    # Each map layer draws something different.
    page.locator("#t").fill("12")
    seen = set()
    for layer in ("belief", "faint", "diff", "none"):
        page.locator("#layer").select_option(layer)
        seen.add(page.evaluate("document.getElementById('mapa').toDataURL()"))
        shot(page, "4_" + layer, full=False)
    assert len(seen) == 4


def test_threshold_and_truth_need_no_new_simulation(open_page):
    page = open_page()
    race(page)
    calls = []
    page.on("request", lambda r: calls.append(r.url))
    before = page.locator("#verdict").inner_text()
    level(page, "90%")
    e = engine(20, 8, 100, (16, 4), (3, 16), 9046, "info_gain", .9)
    expect(page.locator("#verdict")).to_contain_text(f"after {e.readings} readings")
    assert page.locator("#compare tr.now th").inner_text() == "90% sure"
    page.locator("#truth").uncheck()
    expect(page.locator("#light")).to_be_hidden()
    expect(page.locator("#where")).to_contain_text("hidden")
    page.locator("#last").click()
    everything = page.locator("body").inner_text()
    assert "found the light" not in everything and "Found it" not in everything and "Wrong by" not in everything and " off," not in everything
    shot(page, "5_hidden")
    page.locator("#truth").check()
    level(page, "99%")
    expect(page.locator("#verdict")).to_have_text(before)
    assert not calls


def test_repeated_runs_are_instant_and_stale_results_are_marked(open_page):
    page = open_page()
    race(page)
    first = page.locator("#compare").inner_text()
    setting(page, "#sigma", 2)
    expect(page.locator("#stale")).to_be_visible()
    expect(page.locator("#compare")).to_have_text(re.compile("Stop when"))
    race(page)
    expect(page.locator("#stale")).to_be_hidden()
    assert page.locator("#compare").inner_text() != first
    setting(page, "#sigma", 8)
    race(page)
    assert page.locator("#compare").inner_text() == first
    page.locator("#b").select_option("greedy")
    race(page)
    expect(page.locator("#fork")).to_contain_text("same strategy")
    expect(page.locator("#jump")).to_be_hidden()
    page.reload()  # the setup is remembered
    expect(page.locator("#b")).to_have_value("greedy")


def test_cancel_then_run_again(open_page):
    page = open_page()
    race(page)
    old = page.locator("#verdict").inner_text()
    setting(page, "#size", 30); setting(page, "#sigma", .5)
    page.locator("#a").select_option("wander"); page.locator("#b").select_option("sweep_5")
    page.locator("#run").click()
    expect(page.locator("#worklabel")).to_contain_text("at most 300")
    until(page, "document.getElementById('progress').value > 0")
    shot(page, "6_busy", full=False)
    page.locator("#cancel").click()
    expect(page.locator("#message")).to_have_text("Cancelled.")
    expect(page.locator("#run")).to_be_focused()
    page.wait_for_timeout(600)
    assert page.locator("#verdict").inner_text() == old and page.locator("#stale").is_visible()
    page.locator("#run").click(); page.locator("#cancel").click()  # at once, before the server has answered
    setting(page, "#size", 10); setting(page, "#sigma", 8)
    race(page)
    expect(page.locator("#stale")).to_be_hidden()
    expect(page.locator("#namea")).to_have_text("Wander only")


def test_keyboard_only(open_page):
    page = open_page()
    press = page.keyboard.press
    press("Tab"); expect(page.locator(".skip")).to_be_focused()
    press("Tab"); expect(page.locator("#light")).to_be_focused()
    press("ArrowLeft"); press("Shift+ArrowUp")
    expect(page.locator("#where")).to_contain_text("Light at 15.9, 5.0")
    for _ in range(40): press("Shift+ArrowRight")
    expect(page.locator("#where")).to_contain_text("Light at 20.0, 5.0")  # stops at the wall
    press("Tab"); expect(page.locator("#start")).to_be_focused()
    press("Tab"); expect(page.locator("#a")).to_be_focused()
    press("Tab"); press("Tab"); expect(page.locator("#run")).to_be_focused()
    press("Enter")
    expect(page.locator("#results")).to_be_focused(timeout=60_000)
    press("ArrowRight"); press("ArrowRight"); press("ArrowLeft")
    expect(page.locator("#count")).to_contain_text("Reading 2 of")
    press("End"); n = page.locator("#count").inner_text().split()
    assert n[1] == n[3]
    press("Home"); press(" "); expect(page.locator("#play")).to_have_text("Pause")
    press(" "); expect(page.locator("#play")).to_have_text("Play")
    order = []
    for _ in range(14):
        press("Tab"); order.append(page.evaluate("document.activeElement.id || document.activeElement.name"))
    assert order[:4] == ["level", "layer", "truth", "t"] and {"first", "back", "play", "next", "last", "speed", "jump"} <= set(order), order
    page.locator("#levels input:checked").focus(); press("ArrowLeft")
    expect(page.locator("#compare tr.now th")).to_have_text("97.5% sure")


@pytest.mark.parametrize("size", [NARROW, dict(width=700, height=900)])
def test_narrow_screens_with_touch(open_page, size):
    page = open_page(size, has_touch=True, is_mobile=True)
    fits = "document.documentElement.scrollWidth <= innerWidth"
    assert page.evaluate(fits)
    shot(page, f"7_{size['width']}_open")
    # A finger drag, sent as real touch input.
    box, pin = page.locator("#room").bounding_box(), page.locator("#light").bounding_box()
    cdp, at = page.context.new_cdp_session(page), (pin["x"] + pin["width"] / 2, pin["y"] + pin["height"] / 2)
    to = (box["x"] + .25 * box["width"], box["y"] + .25 * box["height"])
    point = lambda f: [dict(x=at[0] + (to[0] - at[0]) * f, y=at[1] + (to[1] - at[1]) * f)]
    cdp.send("Input.dispatchTouchEvent", dict(type="touchStart", touchPoints=point(0)))
    for f in (.2, .5, .8, 1):
        cdp.send("Input.dispatchTouchEvent", dict(type="touchMove", touchPoints=point(f)))
    cdp.send("Input.dispatchTouchEvent", dict(type="touchEnd", touchPoints=[]))
    x, y = map(float, re.search(r"Light at ([\d.]+), ([\d.]+)\.", page.locator("#where").inner_text()).groups())
    assert abs(x - 5) < .3 and abs(y - 15) < .3
    race(page)
    page.wait_for_timeout(200)
    assert page.evaluate(fits)
    expect(page.locator("#verdict")).to_be_in_viewport()
    page.locator("#t").fill("10")
    shot(page, f"7_{size['width']}_result")
    page.locator("#mapa").scroll_into_view_if_needed()
    shot(page, f"7_{size['width']}_view", full=False)
    small = page.evaluate("[...document.querySelectorAll('button,select,input[type=number]')].filter(e => e.offsetParent && e.getBoundingClientRect().height < 43.5).map(e => e.id)")
    assert not small


def test_walls_extremes_and_bad_numbers(open_page):
    page = open_page()
    drag(page, "#light", 40, 40)  # far outside: stays on the corner
    expect(page.locator("#where")).to_contain_text("Light at 20.0, 20.0")
    drag(page, "#start", 20, 20)
    setting(page, "#size", 30)  # things move with the walls
    expect(page.locator("#where")).to_contain_text("Light at 30.0, 30.0. Robot at 30.0, 30.0. 0 m apart")
    setting(page, "#size", 10); setting(page, "#sigma", .5); setting(page, "#strength", 200)
    race(page)
    e = engine(10, .5, 200, (10, 10), (10, 10), 9046, "greedy", .99)
    assert int(page.locator("#compare tbody tr").nth(3).locator("td").nth(1).inner_text()) == e.readings
    shot(page, "8_corner")
    old = page.locator("#verdict").inner_text()
    for bad in ("", "-3", "1.5", "99999999"):
        page.locator("#seed").fill(bad)
        page.locator("#run").click()
        page.wait_for_timeout(100)
        assert page.locator("#run").is_visible() and page.locator("#verdict").inner_text() == old
    page.locator("#reroll").click()
    assert page.locator("#seed").evaluate("e => e.validity.valid")
    setting(page, "#strength", 20); setting(page, "#sigma", 8); setting(page, "#size", 10)
    race(page)
    page.locator("#reset").click()
    expect(page.locator("#where")).to_contain_text("Light at 16.0, 4.0")


def test_light_and_dark_and_a_lost_server(open_page):
    page = open_page(color_scheme="dark")
    race(page)
    page.locator("#jump").click()
    shot(page, "9_dark")
    page.route("**/api/**", lambda r: r.abort())
    page.locator("#reroll").click()
    page.locator("#run").click()
    expect(page.locator("#message")).to_contain_text("not answering")
    expect(page.locator("#run")).to_be_visible()
    open_page.errors[:] = [e for e in open_page.errors if "Failed to load resource" not in e]  # expected here
    page.unroute("**/api/**")
    race(page)
    expect(page.locator("#message")).to_be_empty()
