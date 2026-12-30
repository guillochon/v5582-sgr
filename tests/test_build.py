import numpy as np
from novae import build, days
def test_failed_day_is_not_stored_and_is_tried_again(tmp_path, monkeypatch):
    D = [f"2009010{i}" for i in range(1, 8)]; sick = {"read": {"20090103"}, "map": {"20090106"}}; said = []; calls = []
    monkeypatch.setattr(days, "available", lambda sc: D); monkeypatch.setattr(days, "solutions", lambda sc, d: {i: dict(side=1) for i in range(2 if d == "20090107" else 36)}); monkeypatch.setattr(days, "signature", lambda sc, d: "3611"); monkeypatch.setattr(build.time, "sleep", lambda s: None)
    def read(sc, d):
        if d in sick["read"]: raise OSError("busy")
        return d
    def day_map(cur, sol, near):
        calls.append((cur, near))
        if len(sol) < build.MINF: return None
        if cur in sick["map"]: raise build.Failed("nothing")
        return (np.ones((8, days.NLAT), np.float32),)*2, 0, dict(t=1., side=1, lonS=0., S=np.zeros(3), nf=36)
    monkeypatch.setattr(days, "read", read); monkeypatch.setattr(build, "day_map", day_map); r = str(tmp_path); run = lambda: build.run("A", build.todo("A", r), r, say=lambda *x: said.append(" ".join(map(str, x))))
    assert run() == ["20090102", "20090103", "20090104", "20090106"] and [d for d, _ in build.todo("A", r)] == ["20090102", "20090103", "20090104", "20090106"]; assert any("20090103" in s and "busy" in s for s in said)
    sick["read"].clear(); sick["map"].clear(); calls.clear(); assert run() == [] and build.todo("A", r) == []; assert ("20090102", ["20090101", "20090103"]) in calls       # with both neighbours
    m = (np.full((8, days.NLAT), np.nan, np.float32),)*2; days.save(days.path("A", "20090105", r), m, 0, dict(t=0., side=0, lonS=0., S=np.zeros(3), nf=0, sig="3611")); assert [d for d, _ in build.todo("A", r)] == ["20090105"]       # an empty map of a good day; the day with 2 frames stays empty
def test_frames_of_a_turned_over_spacecraft_do_not_set_the_side():
    sol = {f"{i:02d}": dict(side=-1 if i < 6 else 1) for i in range(36)}; assert list(days.facing(sol)) == [f"{i:02d}" for i in range(6, 36)]; assert len(days.facing({k: dict(side=-v["side"]) for k, v in sol.items()})) == 30
