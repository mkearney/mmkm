/* MMKM — ratings, predictions, bracket and team identities. Static SPA.
   Data: data/live.json (current ratings, model, games), data/bracket.json, data/index.json,
         data/model.json (style dictionary), data/season_<S>.json (identity cards). */
(() => {
  "use strict";
  const $ = (s, el = document) => el.querySelector(s);
  const app = $("#app");
  const tip = $("#tooltip");
  const S = { model: null, index: null, live: null, bracket: null, season: null, data: null, byId: {}, live_by: {}, cache: {} };
  const BLOCKS = [["offense", "Offense", "o"], ["defense", "Defense", "d"], ["roster", "Personnel", "r"]];
  const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  const fmt = (v, d = 1) => (v == null || Number.isNaN(v) ? "–" : Number(v).toFixed(d));
  const sgn = (v, d = 1) => (v == null ? "–" : (v > 0 ? "+" : v < 0 ? "−" : "") + Math.abs(v).toFixed(d));
  const pct = (p, d = 0) => (p == null ? "–" : (100 * p).toFixed(d) + "%");
  const ord = (n) => { n = Math.round(n); const s = ["th", "st", "nd", "rd"], v = n % 100; return n + (s[(v - 20) % 10] || s[v] || s[0]); };
  const Phi = (z) => { const t = 1 / (1 + 0.2316419 * Math.abs(z)); const d = 0.3989423 * Math.exp(-z * z / 2); const p = d * t * (0.3193815 + t * (-0.3565638 + t * (1.781478 + t * (-1.821256 + t * 1.330274)))); return z > 0 ? 1 - p : p; };

  // ---------------------------------------------------------------- theme & tooltip
  const root = document.documentElement;
  try { const t = localStorage.getItem("mmkm-theme"); if (t) root.dataset.theme = t; } catch (e) {}
  $("#theme").onclick = () => {
    const dark = root.dataset.theme ? root.dataset.theme === "dark" : matchMedia("(prefers-color-scheme: dark)").matches;
    root.dataset.theme = dark ? "light" : "dark";
    try { localStorage.setItem("mmkm-theme", root.dataset.theme); } catch (e) {}
  };
  function showTip(html, ev) {
    tip.innerHTML = html; tip.classList.add("show");
    tip.style.left = Math.min(ev.clientX + 14, innerWidth - tip.offsetWidth - 8) + "px";
    tip.style.top = Math.min(ev.clientY + 14, innerHeight - tip.offsetHeight - 8) + "px";
  }
  const hideTip = () => tip.classList.remove("show");

  // ---------------------------------------------------------------- data
  async function getJSON(u) { const r = await fetch(u, { cache: "no-cache" }); if (!r.ok) throw new Error(u); return r.json(); }
  async function loadSeason(s) {
    if (!S.cache[s]) S.cache[s] = await getJSON(`data/season_${s}.json`);
    S.season = s; S.data = S.cache[s];
    S.byId = Object.fromEntries(S.data.teams.map((t) => [t.id, t]));
  }
  const isLive = () => S.live && S.season === S.live.season;
  const M = (b) => S.model.blocks[b];
  const arch = (b, i) => M(b).archetypes[i];
  const tl = (id) => S.live_by[id] || S.byId[id] || { name: id };
  const short = (t) => t.short || t.name;
  const logo = (t, cls = "logo") => (t && t.logo ? `<img class="${cls}" src="${esc(t.logo)}" alt="" loading="lazy">` : `<span class="${cls}"></span>`);
  const tlink = (id) => { const t = tl(id); return `<a class="team-cell" href="${link("team/" + id)}">${logo(t)}<span>${esc(t.name)}</span></a>`; };
  const link = (path) => `#/${path}${S.season !== S.index.current ? `?season=${S.season}` : ""}`;

  // ---------------------------------------------------------------- game model (runs in the browser)
  function features(A, B, loc, venue) {
    const m = S.live.model, a = A.v, b = B.v;
    const poss = Math.min(85, Math.max(55, m.mu_t + a.k_t + b.k_t));
    const x = {
      k_margin: ((a.k_o - a.k_d) - (b.k_o - b.k_d)) * poss / 100,
      r_margin: ((a.r_em ?? 0) - (b.r_em ?? 0)) * poss / 100,
      loc, travel: 0, rest: 0, avail: (a.avail - b.avail) * poss / 100,
    };
    if (venue && venue.lat != null && a.lat != null && b.lat != null) {
      x.travel = Math.log1p(miles(b.lat, b.lon, venue.lat, venue.lon)) - Math.log1p(miles(a.lat, a.lon, venue.lat, venue.lon));
    }
    return { x, poss, a, b };
  }
  function term(name, F) {
    if (name in F.x) return F.x[name];
    const val = (side, k) => { const blk = { of: "of", df: "df", ro: "ro" }[k.slice(0, 2)]; return side[blk][+k.slice(2)]; };
    if (name.startsWith("d_")) { const k = name.slice(2); return val(F.a, k) - val(F.b, k); }
    const [p, q] = name.split("x");
    return val(F.a, p) * val(F.b, q) - val(F.b, p) * val(F.a, q);
  }
  function score(mdl, F) { let mu = 0; mdl.cols.forEach((c, i) => (mu += mdl.coef[i] * term(c, F))); return mu; }
  function predictPair(A, B, site) {
    // site: "home" (A home), "away" (B home), or a venue object / null for neutral
    if (site === "away") { const r = predictPair(B, A, "home"); return { ...r, margin: -r.margin, p: 1 - r.p, edge: -r.edge, ptsA: r.ptsB, ptsB: r.ptsA, parts: Object.fromEntries(Object.entries(r.parts).map(([k, v]) => [k, -v])), terms: r.terms.map((t) => ({ ...t, v: -t.v, flip: !t.flip })) }; }
    const F = features(A, B, site === "home" ? 1 : 0, site && site !== "home" ? site : null);
    const mf = S.live.model.full, mc = S.live.model.core;
    const mu = score(mf, F), core = score(mc, F);
    const sigma = mf.s0 * Math.sqrt(F.poss / 68);
    const base = S.live.model.mu * F.poss / 100;
    const parts = { quality: 0, site: 0, injuries: 0, style: 0, matchup: 0 };
    const terms = [];
    mf.cols.forEach((c, i) => {
      const v = mf.coef[i] * term(c, F);
      if (c === "k_margin" || c === "r_margin") parts.quality += v;
      else if (c === "loc" || c === "travel" || c === "rest") parts.site += v;
      else if (c === "avail") parts.injuries += v;
      else if (c.startsWith("d_")) { parts.style += v; terms.push({ c, v, main: true }); }
      else { parts.matchup += v; terms.push({ c, v }); }
    });
    return { margin: mu, p: Phi(mu / sigma), sigma, edge: mu - core, poss: F.poss, ptsA: base + mu / 2, ptsB: base - mu / 2, parts, terms };
  }
  function miles(la1, lo1, la2, lo2) { const r = Math.PI / 180, a = Math.sin((la2 - la1) * r / 2) ** 2 + Math.cos(la1 * r) * Math.cos(la2 * r) * Math.sin((lo2 - lo1) * r / 2) ** 2; return 3958.8 * 2 * Math.asin(Math.sqrt(a)); }
  const facName = (k) => { const blk = { of: "offense", df: "defense", ro: "roster" }[k.slice(0, 2)]; return M(blk).factors[+k.slice(2)]; };
  function termLabel(t, A, B) {
    if (t.main) { const f = facName(t.c.slice(2)); return `${f.name} (${M({ of: "offense", df: "defense", ro: "roster" }[t.c.slice(2, 4)]) ? (t.c[2] === "o" ? "offense" : t.c[2] === "d" ? "defense" : "personnel") : ""})`; }
    const [p, q] = t.c.split("x"), fp = facName(p), fq = facName(q);
    const kind = (k) => (k.startsWith("of") ? "offense" : k.startsWith("df") ? "defense" : "roster");
    return `${fp.name} (${kind(p)}) × ${fq.name} (${kind(q)})`;
  }

  // ---------------------------------------------------------------- router
  async function route() {
    hideTip();
    const h = location.hash.replace(/^#\/?/, "");
    const [page0, ...args] = h.split("/");
    const page = (page0 || "ratings").split("?")[0];
    const navKey = { team: "ratings", compare: "lab", map: "styles", guide: "styles" }[page] || page;
    document.querySelectorAll("#nav a").forEach((a) => a.classList.toggle("active", a.dataset.route === navKey));
    const q = new URLSearchParams(location.hash.split("?")[1] || "");
    const s = Number(q.get("season")) || S.season || S.index.current;
    if (s !== S.season) { await loadSeason(s); $("#season").value = s; }
    const views = { ratings, games, lab, compare: lab, bracket, team, styles, map: styles, guide, about, method: about, teams: ratings };
    (views[page] || ratings)(...args.map((a) => decodeURIComponent(a.split("?")[0])), q);
    window.scrollTo(0, 0);
  }

  const needLive = () => {
    if (S.live) return false;
    app.innerHTML = `<p class="muted">Live ratings aren't available yet. Run <span class="mono">scripts/refresh.py</span>.</p>`;
    return true;
  };

  // ---------------------------------------------------------------- RATINGS (home)
  function ratings() {
    if (needLive()) return;
    const L = S.live;
    app.innerHTML = `
      <div class="section-head"><div><h1>Power Ratings</h1>
        <p class="muted small" style="margin:0;max-width:70ch">Each team's average predicted margin per 70 possessions against every D-I team on a neutral court, from a model that combines a game-by-game rating, team style, injuries and travel. ${L.teams.length} teams · ${L.season - 1}–${String(L.season).slice(2)} · updated ${esc(L.updated)}.</p></div></div>
      <div class="map-controls">
        <input type="search" id="tq" placeholder="Search teams…" style="flex:1;min-width:160px">
        <select id="tconf"><option value="">All conferences</option></select>
        <div class="seg" id="tview"><button data-v="core" class="on">Ratings</button><button data-v="id">Identity</button></div>
      </div>
      <div class="card tbl-wrap" style="padding:0"><table id="rt" class="rt"></table></div>`;
    const confs = [...new Set(L.teams.map((t) => t.conf).filter(Boolean))].sort();
    $("#tconf").innerHTML += confs.map((c) => `<option>${esc(c)}</option>`).join("");
    let sortK = "rank", asc = true, view = "core";
    const n = L.teams.length;
    const heat = (rank) => { const p = 1 - (rank - 1) / (n - 1); return `background:color-mix(in srgb, var(--accent) ${Math.round(Math.max(0, p - 0.5) * 2 * 28)}%, transparent)`; };
    const cols = () => view === "core" ? [
      ["rank", "#", (t) => t.rank, "r"], ["name", "Team", (t) => t.name], ["conf", "Conf", (t) => t.conf || ""], ["wl", "W-L", (t) => +t.wl.split("-")[0] - t.wl.split("-")[1] / 100, "r"],
      ["power", "Power", (t) => t.power, "r"], ["adj_o", "Adj O", (t) => t.adj_o, "r"], ["adj_d", "Adj D", (t) => t.adj_d, "r"],
      ["adj_em", "Adj EM", (t) => t.adj_em, "r"], ["tempo", "Tempo", (t) => t.tempo, "r"], ["inj", "Injuries", (t) => t.inj_pts, "r"], ["win", "Win % vs D-I", (t) => t.win_pct, "r"],
    ] : [
      ["rank", "#", (t) => t.rank, "r"], ["name", "Team", (t) => t.name], ["power", "Power", (t) => t.power, "r"],
      ["o", "Offense identity", (t) => arch("offense", t.arch.offense).name], ["d", "Defense identity", (t) => arch("defense", t.arch.defense).name], ["p", "Personnel", (t) => arch("roster", t.arch.roster).name],
    ];
    const draw = () => {
      const q = $("#tq").value.trim().toLowerCase(), cf = $("#tconf").value;
      let rows = L.teams.filter((t) => (!q || t.name.toLowerCase().includes(q) || (t.full || "").toLowerCase().includes(q)) && (!cf || t.conf === cf));
      const C = cols(), c = C.find((x) => x[0] === sortK) || C[0];
      rows.sort((a, b) => { const va = c[2](a), vb = c[2](b); return (va > vb ? 1 : va < vb ? -1 : 0) * (asc ? 1 : -1); });
      const mv = (t) => { if (t.prev_rank == null || t.prev_rank === t.rank) return ""; const d = t.prev_rank - t.rank; return `<span class="mv ${d > 0 ? "up" : "dn"}">${d > 0 ? "▲" : "▼"}${Math.abs(d)}</span>`; };
      const body = rows.map((t) => view === "core" ? `<tr>
          <td class="r num">${t.rank}${mv(t)}</td><td>${tlink(t.id)}</td><td class="muted">${esc(t.conf || "")}</td><td class="r num muted">${t.wl}</td>
          <td class="r num"><b>${sgn(t.power)}</b></td>
          <td class="r num"><span class="cell" style="${heat(t.rank_o)}">${fmt(t.adj_o)}</span><sub>${t.rank_o}</sub></td>
          <td class="r num"><span class="cell" style="${heat(t.rank_d)}">${fmt(t.adj_d)}</span><sub>${t.rank_d}</sub></td>
          <td class="r num">${sgn(t.adj_em)}</td><td class="r num">${fmt(t.tempo)}</td>
          <td class="r num ${t.inj_pts < -0.3 ? "neg" : ""}" title="${esc(t.injuries.map((i) => `${i.name}: ${i.status}`).join("\n"))}">${Math.abs(t.inj_pts) < 0.05 ? "—" : sgn(t.inj_pts)}</td>
          <td class="r num">${pct(t.win_pct)}</td></tr>` : `<tr>
          <td class="r num">${t.rank}</td><td>${tlink(t.id)}</td><td class="r num"><b>${sgn(t.power)}</b></td>
          <td><span class="tag o">${esc(arch("offense", t.arch.offense).name)}</span></td><td><span class="tag d">${esc(arch("defense", t.arch.defense).name)}</span></td><td><span class="tag r">${esc(arch("roster", t.arch.roster).name)}</span></td></tr>`).join("");
      $("#rt").innerHTML = `<thead><tr>${C.map(([k, l, , cl]) => `<th data-k="${k}" class="${cl || ""} ${k === sortK ? "sorted" + (asc ? " asc" : "") : ""}">${l}</th>`).join("")}</tr></thead><tbody>${body}</tbody>`;
    };
    $("#rt").onclick = (e) => { const th = e.target.closest("th"); if (!th) return; const k = th.dataset.k; if (k === sortK) asc = !asc; else { sortK = k; asc = ["rank", "name", "conf", "adj_d", "o", "d", "p"].includes(k); } draw(); };
    $("#tview").onclick = (e) => { const b = e.target.closest("button"); if (!b) return; view = b.dataset.v; document.querySelectorAll("#tview button").forEach((x) => x.classList.toggle("on", x === b)); sortK = "rank"; asc = true; draw(); };
    ["tq", "tconf"].forEach((id) => ($("#" + id).oninput = draw));
    draw();
  }

  // ---------------------------------------------------------------- GAMES
  function gameRow(g) {
    const H = tl(g.home), A = tl(g.away);
    const fav = g.p_home >= 0.5 ? H : A, pf = Math.max(g.p_home, 1 - g.p_home);
    const edgeTeam = g.edge > 0 ? H : A;
    const time = new Date(g.date).toLocaleString([], { weekday: "short", hour: "numeric", minute: "2-digit" });
    return `<div class="game">
      <div class="g-meta small muted">${esc(time)} · ${g.neutral ? "neutral" : "at " + esc(H.name)}${g.city ? " · " + esc(g.city) : ""}${g.note ? ` · <span title="${esc(g.note)}">${esc(g.note.split(" - ")[0])}</span>` : ""}</div>
      <div class="g-teams">
        <div class="g-team">${logo(A)}<a href="${link("team/" + g.away)}">${esc(A.name)}</a><span class="muted small">#${A.rank ?? "–"}</span><b class="num">${fmt(g.away_pts, 0)}</b></div>
        <div class="g-team">${logo(H)}<a href="${link("team/" + g.home)}">${esc(H.name)}</a><span class="muted small">#${H.rank ?? "–"}</span><b class="num">${fmt(g.home_pts, 0)}</b></div>
      </div>
      <div class="g-prob"><div class="prob"><i style="width:${(1 - g.p_home) * 100}%"></i><i style="width:${g.p_home * 100}%"></i></div>
        <div class="small"><b>${esc(short(fav))}</b> ${pct(pf)} · by ${fmt(Math.abs(g.margin))}${Math.abs(g.edge) >= 0.75 ? ` · <span class="pill edge" title="How much style matchups move this game vs. ratings alone">matchup edge ${esc(short(edgeTeam))} ${fmt(Math.abs(g.edge))}</span>` : ""}</div>
        <a class="small" href="${link(`lab/${g.away}/${g.home}`)}?site=${g.neutral ? "neutral" : "away"}">Open in Matchup Lab →</a></div>
    </div>`;
  }
  function games() {
    if (needLive()) return;
    const G = S.live.games.slice().sort((a, b) => a.date.localeCompare(b.date));
    const days = [...new Set(G.map((g) => new Date(g.date).toDateString()))];
    app.innerHTML = `
      <div class="section-head"><div><h1>Games</h1><p class="muted small" style="margin:0">Predictions for the next week of D-I games: projected score, win probability and matchup edge.</p></div></div>
      <div class="map-controls"><input type="search" id="gq" placeholder="Filter by team…" style="flex:1;min-width:160px">
        <div class="seg" id="gf"><button data-v="all" class="on">All</button><button data-v="top">Top-100 matchups</button><button data-v="close">Toss-ups</button></div></div>
      <div id="gl"></div>`;
    let f = "all";
    const draw = () => {
      const q = $("#gq").value.trim().toLowerCase();
      $("#gl").innerHTML = days.map((d) => {
        const gs = G.filter((g) => new Date(g.date).toDateString() === d).filter((g) => {
          const H = tl(g.home), A = tl(g.away);
          if (q && !(H.name.toLowerCase().includes(q) || A.name.toLowerCase().includes(q))) return false;
          if (f === "top") return (H.rank || 999) <= 100 && (A.rank || 999) <= 100;
          if (f === "close") return Math.abs(g.p_home - 0.5) < 0.12;
          return true;
        }).sort((a, b) => ((tl(a.home).rank || 999) + (tl(a.away).rank || 999)) - ((tl(b.home).rank || 999) + (tl(b.away).rank || 999)));
        return gs.length ? `<h2 class="day">${esc(new Date(d).toLocaleDateString([], { weekday: "long", month: "short", day: "numeric" }))} <span class="muted small">${gs.length} games</span></h2><div class="games">${gs.map(gameRow).join("")}</div>` : "";
      }).join("") || `<p class="muted">No games match.</p>`;
    };
    $("#gq").oninput = draw;
    $("#gf").onclick = (e) => { const b = e.target.closest("button"); if (!b) return; f = b.dataset.v; document.querySelectorAll("#gf button").forEach((x) => x.classList.toggle("on", x === b)); draw(); };
    draw();
  }

  // ---------------------------------------------------------------- MATCHUP LAB
  function combo(el, onPick, initial) {
    el.innerHTML = `<div class="combo"><input type="text" placeholder="Type a team…" value="${initial ? esc(initial.name) : ""}"><div class="list"></div></div>`;
    const inp = el.querySelector("input"), list = el.querySelector(".list");
    const render = () => {
      const q = inp.value.trim().toLowerCase();
      const ts = S.live.teams.filter((t) => !q || t.name.toLowerCase().includes(q) || (t.full || "").toLowerCase().includes(q)).slice(0, 40);
      list.innerHTML = ts.map((t) => `<div class="opt" data-id="${t.id}">${logo(t)}${esc(t.name)} <span class="muted small">#${t.rank}</span></div>`).join("");
      list.classList.add("open");
    };
    inp.onfocus = () => { inp.select(); render(); };
    inp.oninput = render;
    inp.onblur = () => setTimeout(() => list.classList.remove("open"), 150);
    list.onmousedown = (e) => { const o = e.target.closest(".opt"); if (o) { onPick(o.dataset.id); list.classList.remove("open"); } };
  }
  function lab(a, b, q) {
    if (needLive()) return;
    const T = S.live.teams;
    const A = S.live_by[a] || T[0], B = S.live_by[b] || T[1];
    const site = (q && q.get("site")) || "neutral";
    app.innerHTML = `
      <div class="section-head"><div><h1>Matchup Lab</h1><p class="muted small" style="margin:0;max-width:72ch">Any two teams at any site. The model runs in your browser: game-by-game ratings, injuries, travel to the venue, and learned style-vs-style effects.</p></div></div>
      <div class="card"><div class="lab-pick"><div><label class="small muted">Team A</label><div id="ca"></div></div><div class="vs-mid">vs</div><div><label class="small muted">Team B</label><div id="cb"></div></div></div>
        <div class="pill-row" style="margin-top:12px"><select id="site"></select><button class="chip" id="swap">⇄ swap</button></div></div>
      <div id="lout"></div>`;
    const sites = [["neutral", "Neutral site (no travel)"], ["home", `${A.name} home`], ["away", `${B.name} home`], ...S.live.sites.map((s) => [`v:${s.name}`, `Neutral: ${s.name}`])];
    $("#site").innerHTML = sites.map(([v, l]) => `<option value="${esc(v)}">${esc(l)}</option>`).join("");
    $("#site").value = sites.some((s) => s[0] === site) ? site : "neutral";
    const go = (x, y, st) => (location.hash = link(`lab/${x}/${y}`) + `?site=${encodeURIComponent(st || $("#site").value)}`);
    combo($("#ca"), (id) => go(id, B.id), A);
    combo($("#cb"), (id) => go(A.id, id), B);
    $("#site").onchange = () => go(A.id, B.id);
    $("#swap").onclick = () => go(B.id, A.id, { home: "away", away: "home" }[$("#site").value] || $("#site").value);
    const sv = $("#site").value;
    const venue = sv.startsWith("v:") ? S.live.sites.find((s) => s.name === sv.slice(2)) : null;
    const r = predictPair(A, B, sv === "home" ? "home" : sv === "away" ? "away" : venue);
    const favA = r.margin >= 0;
    const terms = r.terms.filter((t) => !t.main).sort((x, y) => Math.abs(y.v) - Math.abs(x.v)).slice(0, 8);
    const mains = r.terms.filter((t) => t.main).sort((x, y) => Math.abs(y.v) - Math.abs(x.v)).slice(0, 5);
    const tile = (lab, v, sub) => `<div class="tile"><span>${lab}</span><b class="num">${v}</b><small>${sub}</small></div>`;
    const who = (v) => (Math.abs(v) < 0.05 ? "even" : `favors ${esc(short(v > 0 ? A : B))}`);
    const injList = (t) => t.injuries.filter((i) => Math.abs(i.pts) >= 0.05).map((i) => `<li>${esc(i.name)} <span class="muted small">${esc(i.status)} · ${sgn(i.pts)} pts</span></li>`).join("") || `<li class="muted">No availability adjustments.</li>`;
    $("#lout").innerHTML = `
      <div class="card section">
        <div class="vs"><div class="side">${logo(A, "logo-lg")}<div><h2 style="margin:0">${esc(A.name)}</h2><div class="small muted">#${A.rank} · ${esc(A.conf || "")} · ${esc(arch("offense", A.arch.offense).name)} / ${esc(arch("defense", A.arch.defense).name)}</div></div></div>
          <div class="score"><b class="num">${fmt(r.ptsA, 0)}</b><span class="muted small">projected</span><b class="num">${fmt(r.ptsB, 0)}</b></div>
          <div class="side right"><div><h2 style="margin:0">${esc(B.name)}</h2><div class="small muted">#${B.rank} · ${esc(B.conf || "")} · ${esc(arch("offense", B.arch.offense).name)} / ${esc(arch("defense", B.arch.defense).name)}</div></div>${logo(B, "logo-lg")}</div></div>
        <div class="prob big"><i style="width:${r.p * 100}%"><span>${pct(r.p, 1)}</span></i><i style="width:${(1 - r.p) * 100}%"><span>${pct(1 - r.p, 1)}</span></i></div>
        <div class="tiles">
          ${tile("Predicted margin", sgn(r.margin), `${esc(short(A))} perspective · ±${fmt(r.sigma)} (1σ)`)}
          ${tile("Team strength", sgn(r.parts.quality), who(r.parts.quality))}
          ${tile("Site & travel", sgn(r.parts.site), who(r.parts.site))}
          ${tile("Injuries", sgn(r.parts.injuries), who(r.parts.injuries))}
          ${tile("Matchup edge", sgn(r.edge), `style effects · ${who(r.edge)}`)}
        </div>
        <p class="note">Matchup edge = full model minus the same model without style terms: how much these two styles move the game away from what team strength alone implies. ~${Math.round(r.poss)} possessions expected.</p>
      </div>
      <div class="section grid g2">
        <div class="card"><h2>Learned matchup effects</h2><p class="note" style="margin-top:-2px">Offense × defense and personnel × personnel interactions, learned from ~60,000 games. Positive = helps ${esc(short(A))}.</p>
          <table class="clash"><tbody>${terms.map((t) => `<tr><td>${esc(termLabel(t, A, B))}</td><td class="r num ${t.v > 0 ? "pos" : "neg"}">${sgn(t.v, 2)}</td></tr>`).join("")}</tbody></table>
          <h3 style="margin-top:14px">Styles that beat their rating</h3>
          <table class="clash"><tbody>${mains.map((t) => `<tr><td>${esc(termLabel(t, A, B))}</td><td class="r num ${t.v > 0 ? "pos" : "neg"}">${sgn(t.v, 2)}</td></tr>`).join("")}</tbody></table>
        </div>
        <div class="card"><h2>Availability</h2><h3>${esc(A.name)}</h3><ul class="clean arrow">${injList(A)}</ul><h3 style="margin-top:12px">${esc(B.name)}</h3><ul class="clean arrow">${injList(B)}</ul>
          <p class="note">From the Covers and Rotowire injury reports, players missing their team's last two games, and <span class="mono">overrides/injuries.yaml</span>. Points are model-scaled margin impact.</p></div>
      </div>
      <div class="section grid g3">${BLOCKS.map(([bk, lab]) => `<div class="card"><h2>${lab}</h2><p class="note"><span style="color:var(--accent)">●</span> ${esc(short(A))} &nbsp; <span style="color:var(--hot)">●</span> ${esc(short(B))}</p><div class="sliders">${M(bk).factors.map((f, i) => slider(f, A.v[{ offense: "of", defense: "df", roster: "ro" }[bk]][i], 0, Phi(A.v[{ offense: "of", defense: "df", roster: "ro" }[bk]][i]), false, B.v[{ offense: "of", defense: "df", roster: "ro" }[bk]][i])).join("")}</div></div>`).join("")}</div>`;
  }

  // ---------------------------------------------------------------- BRACKET
  function bracket() {
    if (!S.bracket || needLive()) { if (!S.bracket) app.innerHTML = `<p class="muted">Bracket not available yet.</p>`; return; }
    const B = S.bracket, R = B.rounds;
    let mode = "pick";
    app.innerHTML = `
      <div class="section-head"><div><h1>${B.projected ? "Projected " : ""}2027 Bracket</h1>
        <p class="muted small" style="margin:0;max-width:75ch">${B.projected ? "Projected 76-team field from current Power ratings: automatic bid = top team in each conference, then the best at-large teams, seeded on an S-curve. The real bracket loads automatically from ESPN on Selection Sunday." : "Official bracket."} Probabilities are exact, not simulated, and use travel to each 2027 site (first rounds pod-assigned; regionals ${esc(Object.values(B.sites.regions).join(", "))}; Final Four ${esc(B.sites.final_four)}).</p></div></div>
      <div class="map-controls"><div class="seg" id="bm"><button data-v="pick" class="on">Pool-optimal picks</button><button data-v="likely">Most likely</button></div>
        <span class="small muted">Pool-optimal maximizes expected points in a standard 1-2-4-8-16-32 pool; most likely takes the favorite in every game.</span></div>
      <div id="bk"></div>
      <div class="section card"><div class="section-head"><h2>Advancement probabilities</h2><input type="search" id="bq" placeholder="Filter…"></div><div class="tbl-wrap"><table id="bt" class="adv"></table></div></div>`;
    const draw = () => {
      const g = B.games;
      const node = (gm) => {
        const w = gm[mode];
        const kids = gm.kids.map((k) => (String(k).startsWith("g") ? B.games[+k.slice(1)][mode] : k));
        const tm = (id) => { const t = tl(id), bt = B.teams.find((x) => x.id === id); const p = gm.top.find((x) => x[0] === id); return `<div class="bt ${id === w ? "win" : ""}"><span class="sd">${bt?.seed ?? ""}</span>${logo(t)}<span class="nm">${esc(short(t))}</span><span class="pp num">${p ? pct(p[1]) : ""}</span></div>`; };
        return `<div class="bg">${kids.map(tm).join("")}</div>`;
      };
      $("#bk").innerHTML = B.regions.map((reg) => {
        const rounds = [0, 1, 2, 3, 4].map((r) => g.filter((x) => x.round === r && x.region === reg));
        return `<div class="card section region"><h2>${esc(reg)} <span class="muted small">${esc(B.sites.regions[reg] || "")}</span></h2><div class="rounds">${rounds.map((gs, r) => gs.length ? `<div class="rcol"><div class="rh small muted">${esc(R[r])}</div>${gs.map(node).join("")}</div>` : "").join("")}</div></div>`;
      }).join("") + `<div class="card section region"><h2>Final Four <span class="muted small">${esc(B.sites.final_four)}</span></h2><div class="rounds">${[5, 6].map((r) => `<div class="rcol"><div class="rh small muted">${R[r]}</div>${g.filter((x) => x.round === r).map(node).join("")}</div>`).join("")}<div class="rcol"><div class="rh small muted">Champion</div><div class="bg champ">${(() => { const c = g.find((x) => x.round === 6)[mode]; const t = tl(c); return `<div class="bt win">${logo(t)}<span class="nm">${esc(t.name)}</span></div>`; })()}</div></div></div></div>`;
    };
    const drawT = () => {
      const q = $("#bq").value.trim().toLowerCase();
      const rows = B.teams.filter((t) => !q || (t.name || "").toLowerCase().includes(q));
      const cell = (p) => `<td class="r num"><span class="cell" style="background:color-mix(in srgb, var(--accent) ${Math.round(p * 60)}%, transparent)">${p >= 0.995 ? "✓" : p < 0.001 ? "·" : pct(p, p < 0.1 ? 1 : 0)}</span></td>`;
      $("#bt").innerHTML = `<thead><tr><th>Team</th><th class="r">Seed</th><th>Region</th>${R.slice(1).map((r, i) => `<th class="r">${["R32", "S16", "E8", "F4", "Final", "Champ"][i]}</th>`).join("")}</tr></thead><tbody>${rows.map((t) => `<tr><td>${tlink(t.id)}${t.opening ? ` <span class="pill">opening rd: ${pct(t.p[0])}</span>` : ""}</td><td class="r num">${t.seed}</td><td class="muted">${esc(t.region)}</td>${t.p.slice(1).map(cell).join("")}</tr>`).join("")}</tbody>`;
    };
    $("#bm").onclick = (e) => { const b = e.target.closest("button"); if (!b) return; mode = b.dataset.v === "pick" ? "pick" : "likely"; document.querySelectorAll("#bm button").forEach((x) => x.classList.toggle("on", x === b)); draw(); };
    $("#bq").oninput = drawT;
    draw(); drawT();
  }

  // ---------------------------------------------------------------- STYLES (map) & GUIDE
  function styles() {
    const d = S.data;
    app.innerHTML = `
      <section class="hero"><div><h1>How every team plays, separate from how good it is.</h1>
          <p>Each Division I team gets an offensive, defensive and personnel identity, learned from play-by-play shot profiles, ball movement, pace, pressure, rebounding and roster build. Team strength is removed first, so these are styles, not rankings. <a href="${link("guide")}">Style guide →</a></p></div>
        <div class="kpis"><div class="kpi"><b>${d.teams.length}</b><span>teams profiled</span></div><div class="kpi"><b>${M("offense").factors.length + M("defense").factors.length + M("roster").factors.length}</b><span>style dimensions</span></div><div class="kpi"><b>${M("offense").archetypes.length + M("defense").archetypes.length}</b><span>archetypes (O + D)</span></div></div></section>
      <section class="section card"><div class="section-head"><h2>Style map</h2><span class="muted small">Each dot is a team. Hover for details, click to open its identity card.</span></div>
        <div class="map-controls"><label>X</label><select id="mx"></select><label>Y</label><select id="my"></select><input type="search" id="mq" placeholder="Find a team…" style="flex:1;min-width:140px"></div>
        <div class="map-controls"><span class="small muted" style="margin-right:4px">Highlight archetype:</span><div class="chips" id="mchips"></div></div><div class="map-wrap" id="map"></div></section>
      <section class="section grid g3" id="archsum"></section>`;
    const opts = [];
    BLOCKS.forEach(([b, lab]) => M(b).factors.forEach((f, i) => opts.push([`${b}:${i}`, `${lab}: ${f.name}`])));
    const optHtml = opts.map(([v, l]) => `<option value="${v}">${esc(l)}</option>`).join("");
    $("#mx").innerHTML = optHtml; $("#my").innerHTML = optHtml; $("#mx").value = "offense:0"; $("#my").value = "defense:0";
    let hl = null;
    const chips = [];
    BLOCKS.slice(0, 2).forEach(([b, lab]) => M(b).archetypes.forEach((a, i) => chips.push([`${b}:${i}`, a.name, lab])));
    $("#mchips").innerHTML = chips.map(([k, n, l]) => `<button class="chip" data-k="${k}" title="${l}">${esc(n)}</button>`).join("");
    $("#mchips").onclick = (e) => { const c = e.target.closest(".chip"); if (!c) return; hl = hl === c.dataset.k ? null : c.dataset.k; document.querySelectorAll("#mchips .chip").forEach((x) => x.classList.toggle("on", x.dataset.k === hl)); draw(); };
    const draw = () => styleMap($("#map"), $("#mx").value, $("#my").value, hl, $("#mq").value.trim().toLowerCase());
    ["mx", "my"].forEach((id) => ($("#" + id).onchange = draw)); $("#mq").oninput = draw; draw(); window.onresize = draw;
    $("#archsum").innerHTML = BLOCKS.map(([b, lab]) => {
      const counts = M(b).archetypes.map((a, i) => [a, d.teams.filter((t) => t.blocks[b].primary === i)]);
      return `<div class="card"><h2>${lab} archetypes</h2><ul class="clean arrow">${counts.map(([a, ts]) => {
        const top = ts.sort((x, y) => y.blocks[b].members[a.idx] - x.blocks[b].members[a.idx]).slice(0, 3);
        return `<li><b>${esc(a.name)}</b> <span class="muted small">${ts.length} teams</span><br><span class="small muted">${top.map((t) => `<a href="${link("team/" + t.id)}">${esc(short(t))}</a>`).join(", ")}</span></li>`;
      }).join("")}</ul></div>`;
    }).join("");
  }
  function styleMap(el, xk, yk, hl, q) {
    const [xb, xi] = xk.split(":"), [yb, yi] = yk.split(":");
    const W = el.clientWidth, H = Math.max(320, Math.min(560, W * 0.62)), m = { l: 18, r: 18, t: 22, b: 30 };
    const teams = S.data.teams;
    const xs = teams.map((t) => t.blocks[xb].scores[xi]), ys = teams.map((t) => t.blocks[yb].scores[yi]);
    const lim = Math.max(2.5, ...xs.map(Math.abs), ...ys.map(Math.abs)) * 1.05;
    const sx = (v) => m.l + ((v + lim) / (2 * lim)) * (W - m.l - m.r), sy = (v) => H - m.b - ((v + lim) / (2 * lim)) * (H - m.t - m.b);
    const fx = M(xb).factors[xi], fy = M(yb).factors[yi];
    const [hb, hi] = hl ? hl.split(":") : [null, null];
    let dots = "", labels = "";
    const order = teams.map((t, i) => i).sort((a, b) => (hb && teams[a].blocks[hb].primary == hi) - (hb && teams[b].blocks[hb].primary == hi));
    for (const i of order) {
      const t = teams[i], isH = hb && t.blocks[hb].primary == hi, isQ = q && (t.name.toLowerCase().includes(q) || (t.abbr || "").toLowerCase() === q);
      dots += `<circle class="dotm${isH ? " hl" : ""}${isQ ? " sel" : ""}" data-i="${i}" cx="${sx(xs[i]).toFixed(1)}" cy="${sy(ys[i]).toFixed(1)}" r="${isQ ? 7 : isH ? 5.5 : 4.5}"/>`;
      if (isQ) labels += `<text x="${sx(xs[i]) + 9}" y="${sy(ys[i]) + 4}" style="font-size:12px;font-weight:600;fill:var(--text)">${esc(short(t))}</text>`;
    }
    el.innerHTML = `<svg width="${W}" height="${H}" role="img" aria-label="Scatter of teams by ${esc(fx.name)} and ${esc(fy.name)}">
      <g class="axis"><line x1="${sx(0)}" x2="${sx(0)}" y1="${m.t}" y2="${H - m.b}"/><line x1="${m.l}" x2="${W - m.r}" y1="${sy(0)}" y2="${sy(0)}"/></g>
      <text x="${m.l}" y="${H - 8}" style="font-size:12px">← ${esc(fx.low)}</text><text x="${W - m.r}" y="${H - 8}" text-anchor="end" style="font-size:12px">${esc(fx.high)} →</text>
      <text x="${sx(0) + 6}" y="${m.t - 6}" style="font-size:12px">↑ ${esc(fy.high)}</text><text x="${sx(0) + 6}" y="${H - m.b - 6}" style="font-size:12px">↓ ${esc(fy.low)}</text>${dots}${labels}</svg>`;
    const svg = el.querySelector("svg");
    svg.onmousemove = (e) => { const c = e.target.closest("circle"); if (!c) return hideTip(); const t = teams[c.dataset.i];
      showTip(`<b>${esc(t.name)}</b> · ${esc(t.conf || "")}<br>O: ${esc(arch("offense", t.blocks.offense.primary).name)}<br>D: ${esc(arch("defense", t.blocks.defense.primary).name)}<br>${esc(fx.name)}: ${ord(t.blocks[xb].pct[xi] * 100)} pct<br>${esc(fy.name)}: ${ord(t.blocks[yb].pct[yi] * 100)} pct`, e); };
    svg.onmouseleave = hideTip;
    svg.onclick = (e) => { const c = e.target.closest("circle"); if (c) location.hash = link("team/" + teams[c.dataset.i].id); };
  }
  function guide() {
    const d = S.data;
    const lead = (b, i, dir) => d.teams.slice().sort((x, y) => dir * (y.blocks[b].scores[i] - x.blocks[b].scores[i])).slice(0, 4).map((t) => `<a href="${link("team/" + t.id)}">${esc(short(t))}</a>`).join(", ");
    app.innerHTML = `<div class="section-head"><h1>Style guide</h1><span class="muted small">Every dimension was found by factor analysis on ${S.model.n_train} team-seasons, then named.</span></div>
      ${BLOCKS.map(([b, lab]) => `<section class="section"><h2>${lab} dimensions</h2><div class="grid g3">${M(b).factors.map((f, i) => `<div class="card factor-card">
            <h3>${esc(f.name)}</h3><p class="small muted" style="margin:2px 0 6px">${esc(f.desc)}</p><div class="poles2"><span>← ${esc(f.low)}</span><span>${esc(f.high)} →</span></div>
            <div class="loads">${f.loadings.slice(0, 6).map((l) => `<div class="load"><span>${esc(l.label)}</span><span class="bar"><i style="${l.w >= 0 ? `left:50%;width:${Math.min(50, Math.abs(l.w) * 50)}%;background:var(--accent)` : `right:50%;width:${Math.min(50, Math.abs(l.w) * 50)}%;background:var(--hot)`}"></i></span></div>`).join("")}</div>
            <div class="examples"><b>Most:</b> ${lead(b, i, 1)}<br><b>Least:</b> ${lead(b, i, -1)}</div></div>`).join("")}</div>
          <h2 style="margin-top:20px">${lab} archetypes</h2><div class="grid g3">${M(b).archetypes.map((a, i) => { const mem = d.teams.filter((t) => t.blocks[b].primary === i).sort((x, y) => y.blocks[b].members[i] - x.blocks[b].members[i]);
            return `<div class="card"><h3>${esc(a.name)}</h3><p class="small muted" style="margin:2px 0 8px">${esc(a.desc)}</p><div class="chips">${a.signature.map((s) => `<span class="tag">${esc(s)}</span>`).join("")}</div>
              <div class="examples"><b>${mem.length} teams this season</b>${mem.length ? ": " + mem.slice(0, 6).map((t) => `<a href="${link("team/" + t.id)}">${esc(short(t))}</a>`).join(", ") : ""}</div>${a.history ? `<div class="examples"><b>Historical examples:</b> ${esc(a.history)}</div>` : ""}</div>`; }).join("")}</div></section>`).join("")}`;
  }

  // ---------------------------------------------------------------- TEAM page
  function slider(f, score, sd, p, strong, score2) {
    const lo = Phi(score - sd) * 100, hi = Phi(score + sd) * 100;
    const extra = score2 != null ? `<span class="pt b" style="left:${(Phi(score2) * 100).toFixed(1)}%" title="comparison"></span>` : "";
    return `<div class="slider${strong ? " strong" : ""}"><div class="lab"><b>${esc(f.name)}</b><span class="pct num">${ord(p * 100)} pct</span></div>
      <div class="track"><span class="mid"></span>${sd ? `<span class="band" style="left:${lo.toFixed(1)}%;width:${Math.max(hi - lo, 1).toFixed(1)}%"></span>` : ""}${extra}<span class="pt" style="left:${Phi(score) * 100}%"></span></div>
      <div class="poles"><span>${esc(f.low)}</span><span>${esc(f.high)}</span></div></div>`;
  }
  function idCard(t, b, lab) {
    const B = t.blocks[b], a = arch(b, B.primary), a2 = arch(b, B.secondary), p1 = B.members[B.primary], p2 = B.members[B.secondary];
    return `<div class="id-card" style="--c:${b === "offense" ? "var(--hot)" : b === "defense" ? "var(--accent)" : "var(--text-3)"}"><div class="kind">${lab} identity</div><div class="arch">${esc(a.name)}</div>
      <div class="small muted">${Math.round(p1 * 100)}% match${p2 > 0.12 ? ` · secondary: <b>${esc(a2.name)}</b> (${Math.round(p2 * 100)}%)` : ""}</div>
      <div class="memb"><i style="width:${p1 * 100}%"></i><i style="width:${p2 * 100}%"></i></div><p class="desc">${esc(a.desc)}</p></div>`;
  }
  function team(id) {
    const t = S.byId[id];
    if (!t) { app.innerHTML = `<p>Team not found for this season. <a href="${link("ratings")}">All teams</a></p>`; return; }
    const L = isLive() ? S.live_by[id] : null;
    const ev = (t.evidence || []).map((e) => `<tr><td>${esc(e.label)}</td><td class="r num">${esc(e.value)}</td><td class="r num muted">${esc(e.avg)}</td><td><span class="pbar"><i style="width:${e.pct}%"></i></span> <span class="small muted num">${ord(e.pct)}</span></td></tr>`).join("");
    const strongSet = new Set((t.traits || []).map((x) => x.block + ":" + x.idx));
    const upcoming = L ? S.live.games.filter((g) => g.home === id || g.away === id).sort((a, b) => a.date.localeCompare(b.date)) : [];
    const ratingsBox = L ? `<div class="ratings">
        <div class="rating"><span>Power</span><b class="num">${sgn(L.power)}</b><span>#${L.rank}</span></div>
        <div class="rating"><span>Adj O</span><b class="num">${fmt(L.adj_o)}</b><span>#${L.rank_o}</span></div>
        <div class="rating"><span>Adj D</span><b class="num">${fmt(L.adj_d)}</b><span>#${L.rank_d}</span></div>
        <div class="rating"><span>Tempo</span><b class="num">${fmt(L.tempo)}</b><span>${L.wl}</span></div></div>` : `<div class="ratings">
        <div class="rating"><span>Adj EM</span><b class="num">${fmt(t.adj_em)}</b><span>#${t.rank}</span></div>
        <div class="rating"><span>Adj O</span><b class="num">${fmt(t.adj_o)}</b><span>#${t.rank_o}</span></div>
        <div class="rating"><span>Adj D</span><b class="num">${fmt(t.adj_d)}</b><span>#${t.rank_d}</span></div>
        <div class="rating"><span>Tempo</span><b class="num">${fmt(t.tempo)}</b><span>poss/40</span></div></div>`;
    app.innerHTML = `
      <div class="card"><div class="team-head">${logo(t, "logo-lg")}<div class="meta"><h1 style="margin:0">${esc(t.name)}</h1>
            <div class="muted">${esc(t.conf || "")} · ${t.games} D-I games · <span class="conf-badge conf-${t.confidence.level}" title="${esc(t.confidence.notes.join(" · "))}">${t.confidence.level} confidence</span></div></div>${ratingsBox}</div>
        <p style="margin:14px 0 0;font-size:16px">${esc(t.headline)}</p><div class="identity">${BLOCKS.map(([b, lab]) => idCard(t, b, lab)).join("")}</div></div>
      ${L ? `<div class="section grid g2">
        <div class="card"><h2>Upcoming</h2>${upcoming.length ? `<div class="games">${upcoming.map(gameRow).join("")}</div>` : `<p class="muted">No games in the next week.</p>`}</div>
        <div class="card"><h2>Availability</h2><ul class="clean arrow">${L.injuries.map((i) => `<li>${esc(i.name)} <span class="muted small">${esc(i.status)} · ${sgn(i.pts)} pts</span></li>`).join("") || `<li class="muted">Full strength: no injuries or recent absences flagged.</li>`}</ul>
          <p class="note">Net availability adjustment: <b>${sgn(L.inj_pts)}</b> pts per game. <a href="${link("lab/" + id)}">Open in Matchup Lab →</a></p></div></div>` : ""}
      <div class="section grid g2">
        <div class="card"><h2>Strengths</h2><ul class="clean plus">${t.strengths.map((s) => `<li>${esc(s)}</li>`).join("") || "<li class='muted'>Nothing stands out yet.</li>"}</ul></div>
        <div class="card"><h2>Vulnerabilities</h2><ul class="clean minus">${t.weaknesses.map((s) => `<li>${esc(s)}</li>`).join("") || "<li class='muted'>No clear weak spots yet.</li>"}</ul></div></div>
      <div class="section grid g2">
        <div class="card"><h2>Matchup notes</h2><h3 style="margin-top:8px">Likely to like facing</h3><ul class="clean arrow">${t.matchups.favorable.map((s) => `<li>${esc(s)}</li>`).join("") || "<li class='muted'>—</li>"}</ul>
          <h3 style="margin-top:14px">Watch out for</h3><ul class="clean arrow">${t.matchups.risky.map((s) => `<li>${esc(s)}</li>`).join("") || "<li class='muted'>—</li>"}</ul>
          <p class="note" style="margin-top:12px">Descriptive notes from this team's style profile. The Matchup Lab shows the effects learned from game results.</p></div>
        <div class="card"><h2>Recent changes & context</h2><ul class="clean warn">${t.changes.map((s) => `<li>${esc(s)}</li>`).join("") || "<li class='muted'>No significant style shift in recent games.</li>"}</ul>
          <ul class="clean arrow" style="margin-top:10px">${t.context.map((s) => `<li>${esc(s)}</li>`).join("")}</ul></div></div>
      <div class="section grid g3">${BLOCKS.map(([b, lab]) => `<div class="card"><h2>${lab} dimensions</h2><p class="note" style="margin-top:-2px">Percentile vs. all team-seasons. Band = uncertainty${t.recent ? "; orange dot = last ~8 games" : ""}. ● = signature trait.</p><div class="sliders">${M(b).factors.map((f, i) => slider(f, t.blocks[b].scores[i], t.blocks[b].sd[i], t.blocks[b].pct[i], strongSet.has(b + ":" + i), t.recent ? t.recent[b][i] : null)).join("")}</div></div>`).join("")}</div>
      <div class="section card"><h2>Supporting evidence</h2><p class="note">Opponent- and venue-adjusted stats behind the identity, vs. the D-I average this season.</p>
        <div class="tbl-wrap"><table class="evidence"><thead><tr><th>Stat</th><th class="r">${esc(short(t))}</th><th class="r">D-I avg</th><th>Percentile</th></tr></thead><tbody>${ev}</tbody></table></div></div>`;
  }

  // ---------------------------------------------------------------- METHOD
  function about() {
    const bt = S.live && S.live.backtest;
    let table = "";
    if (bt) {
      const m = bt.models, r = (x) => (x == null ? "–" : x.toFixed(4));
      table = `<h2>Backtest</h2><p>Forward-chained: train on seasons before <i>S</i>, predict every game of <i>S</i> using only information available the day before, for ${bt.seasons[0]}–${bt.seasons[1]}. That's ${bt.n_games.toLocaleString()} games, ${bt.n_tourney} of them in the NCAA tournament. Log loss; lower is better.</p>
        <div class="tbl-wrap card" style="padding:0"><table><thead><tr><th>Model</th><th class="r">All games</th><th class="r">NCAA tournament</th><th class="r">Tourney games with a closing line (n=${bt.n_lines})</th></tr></thead><tbody>
        <tr><td>Dynamic rating + home court</td><td class="r num">${r(m.ratings.all_ll)}</td><td class="r num">${r(m.ratings.t_ll)}</td><td class="r num">${r(m.ratings.line_games_ll)}</td></tr>
        <tr><td>+ travel, rest, injuries/availability</td><td class="r num">${r(m.core.all_ll)}</td><td class="r num">${r(m.core.t_ll)}</td><td class="r num">${r(m.core.line_games_ll)}</td></tr>
        <tr><td><b>+ style main effects & matchup interactions (live model)</b></td><td class="r num"><b>${r(m.full.all_ll)}</b></td><td class="r num">${r(m.full.t_ll)}</td><td class="r num">${r(m.full.line_games_ll)}</td></tr>
        <tr><td class="muted">Closing betting line (benchmark only)</td><td class="r num">–</td><td class="r num">–</td><td class="r num">${r(m.closing_line.line_games_ll)}</td></tr></tbody></table></div>
        <p class="note">Style effects improve all-game predictions by a small but statistically clear amount. On the 468 tournament games the difference is within noise in either direction. The ratings are about level with the closing line on tournament games.</p>`;
    }
    app.innerHTML = `<div class="prose">${S.model.method_html}${table}</div>`;
  }

  // ---------------------------------------------------------------- boot
  (async () => {
    try {
      [S.index, S.model] = await Promise.all([getJSON("data/index.json"), getJSON("data/model.json")]);
      try { S.live = await getJSON("data/live.json"); S.live_by = Object.fromEntries(S.live.teams.map((t) => [t.id, t])); } catch (e) { S.live = null; }
      try { S.bracket = await getJSON("data/bracket.json"); } catch (e) { S.bracket = null; }
      BLOCKS.forEach(([b]) => M(b).archetypes.forEach((a, i) => (a.idx = i)));
      $("#season").innerHTML = S.index.seasons.slice().reverse().map((s) => `<option value="${s}">${s - 1}–${String(s).slice(2)}</option>`).join("");
      $("#season").onchange = async (e) => { await loadSeason(Number(e.target.value)); const h = location.hash.split("?")[0] || "#/"; location.hash = h + (S.season !== S.index.current ? `?season=${S.season}` : ""); route(); };
      await loadSeason(S.index.current);
      $("#season").value = S.index.current;
      $("#asof").textContent = S.live ? `Updated ${S.live.updated}` : `Data through ${S.data.asof}`;
      addEventListener("hashchange", route);
      route();
    } catch (e) { app.innerHTML = `<p class="muted">Could not load data (${esc(e.message)}).</p>`; }
  })();
})();
