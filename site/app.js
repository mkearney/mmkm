/* MMKM Team Styles — static SPA. Data: data/index.json, data/model.json, data/season_<S>.json */
(() => {
  "use strict";
  const $ = (s, el = document) => el.querySelector(s);
  const app = $("#app");
  const tip = $("#tooltip");
  const state = { model: null, index: null, season: null, data: null, byId: {}, cache: {} };
  const BLOCKS = [["offense", "Offense", "o"], ["defense", "Defense", "d"], ["roster", "Personnel", "r"]];
  const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  const fmt = (v, d = 1) => (v == null || Number.isNaN(v) ? "–" : Number(v).toFixed(d));
  const ord = (n) => { n = Math.round(n); const s = ["th", "st", "nd", "rd"], v = n % 100; return n + (s[(v - 20) % 10] || s[v] || s[0]); };
  const Phi = (z) => { const t = 1 / (1 + 0.2316419 * Math.abs(z)); const d = 0.3989423 * Math.exp(-z * z / 2); const p = d * t * (0.3193815 + t * (-0.3565638 + t * (1.781478 + t * (-1.821256 + t * 1.330274)))); return z > 0 ? 1 - p : p; };

  // ---------------------------------------------------------------- theme
  const root = document.documentElement;
  try { const t = localStorage.getItem("mmkm-theme"); if (t) root.dataset.theme = t; } catch (e) {}
  $("#theme").onclick = () => {
    const dark = root.dataset.theme ? root.dataset.theme === "dark" : matchMedia("(prefers-color-scheme: dark)").matches;
    root.dataset.theme = dark ? "light" : "dark";
    try { localStorage.setItem("mmkm-theme", root.dataset.theme); } catch (e) {}
  };

  // ---------------------------------------------------------------- tooltip
  function showTip(html, ev) {
    tip.innerHTML = html; tip.classList.add("show");
    const x = Math.min(ev.clientX + 14, innerWidth - tip.offsetWidth - 8);
    const y = Math.min(ev.clientY + 14, innerHeight - tip.offsetHeight - 8);
    tip.style.left = x + "px"; tip.style.top = y + "px";
  }
  const hideTip = () => tip.classList.remove("show");

  // ---------------------------------------------------------------- data
  async function getJSON(u) { const r = await fetch(u, { cache: "no-cache" }); if (!r.ok) throw new Error(u); return r.json(); }
  async function loadSeason(s) {
    if (!state.cache[s]) state.cache[s] = await getJSON(`data/season_${s}.json`);
    state.season = s; state.data = state.cache[s];
    state.byId = Object.fromEntries(state.data.teams.map((t) => [t.id, t]));
    $("#asof").textContent = `Season ${s - 1}–${String(s).slice(2)} · data through ${state.data.asof}`;
  }
  const M = (b) => state.model.blocks[b];
  const arch = (b, i) => M(b).archetypes[i];
  const teamName = (t) => t.short || t.name;
  const logo = (t, cls = "logo") => t.logo ? `<img class="${cls}" src="${esc(t.logo)}" alt="" loading="lazy">` : `<span class="${cls}"></span>`;
  const archTag = (t, b, cls) => { const a = arch(b, t.blocks[b].primary); return `<span class="tag ${cls}">${esc(a.name)}</span>`; };

  // ---------------------------------------------------------------- router
  async function route() {
    hideTip();
    const h = location.hash.replace(/^#\/?/, "");
    const [page, ...args] = h.split("/");
    document.querySelectorAll("#nav a").forEach((a) => a.classList.toggle("active", a.dataset.route === (page || "home") || (page === "team" && a.dataset.route === "teams")));
    const q = new URLSearchParams(location.hash.split("?")[1] || "");
    const s = Number(q.get("season")) || state.season || state.index.current;
    if (s !== state.season) { await loadSeason(s); $("#season").value = s; }
    const views = { "": home, home, teams, team, compare, styles, about };
    (views[page.split("?")[0]] || home)(...args.map((a) => decodeURIComponent(a.split("?")[0])));
    window.scrollTo(0, 0);
  }
  const link = (path) => `#/${path}${state.season !== state.index.current ? `?season=${state.season}` : ""}`;

  // ---------------------------------------------------------------- home / style map
  function home() {
    const d = state.data, nT = d.teams.length;
    const offA = M("offense").archetypes.length, defA = M("defense").archetypes.length;
    app.innerHTML = `
      <section class="hero">
        <div>
          <h1>How every team plays, separate from how good it is.</h1>
          <p>Each Division I team gets an offensive, defensive and personnel identity, learned from play-by-play shot profiles, ball movement, pace, pressure, rebounding and roster build. Team strength is removed first, so these are styles, not rankings.</p>
        </div>
        <div class="kpis">
          <div class="kpi"><b>${nT}</b><span>teams profiled</span></div>
          <div class="kpi"><b>${M("offense").factors.length + M("defense").factors.length + M("roster").factors.length}</b><span>style dimensions</span></div>
          <div class="kpi"><b>${offA + defA}</b><span>archetypes (O + D)</span></div>
        </div>
      </section>
      <section class="section card">
        <div class="section-head"><h2>Style map</h2><span class="muted small">Each dot is a team. Hover for details, click to open its identity card.</span></div>
        <div class="map-controls">
          <label>X</label><select id="mx"></select>
          <label>Y</label><select id="my"></select>
          <input type="search" id="mq" placeholder="Find a team…" style="flex:1;min-width:140px">
        </div>
        <div class="map-controls"><span class="small muted" style="margin-right:4px">Highlight archetype:</span><div class="chips" id="mchips"></div></div>
        <div class="map-wrap" id="map"></div>
      </section>
      <section class="section grid g3" id="archsum"></section>`;
    const opts = [];
    BLOCKS.forEach(([b, lab]) => M(b).factors.forEach((f, i) => opts.push([`${b}:${i}`, `${lab}: ${f.name}`])));
    const optHtml = opts.map(([v, l]) => `<option value="${v}">${esc(l)}</option>`).join("");
    $("#mx").innerHTML = optHtml; $("#my").innerHTML = optHtml;
    $("#mx").value = "offense:0"; $("#my").value = "defense:0";
    let hl = null;
    const chips = [];
    BLOCKS.slice(0, 2).forEach(([b, lab]) => M(b).archetypes.forEach((a, i) => chips.push([`${b}:${i}`, a.name, lab])));
    $("#mchips").innerHTML = chips.map(([k, n, l]) => `<button class="chip" data-k="${k}" title="${l}">${esc(n)}</button>`).join("");
    $("#mchips").onclick = (e) => {
      const c = e.target.closest(".chip"); if (!c) return;
      hl = hl === c.dataset.k ? null : c.dataset.k;
      document.querySelectorAll("#mchips .chip").forEach((x) => x.classList.toggle("on", x.dataset.k === hl));
      draw();
    };
    const draw = () => styleMap($("#map"), $("#mx").value, $("#my").value, hl, $("#mq").value.trim().toLowerCase());
    ["mx", "my"].forEach((id) => ($("#" + id).onchange = draw));
    $("#mq").oninput = draw;
    draw();
    window.onresize = draw;
    // archetype summary
    $("#archsum").innerHTML = BLOCKS.map(([b, lab, cls]) => {
      const counts = M(b).archetypes.map((a, i) => [a, d.teams.filter((t) => t.blocks[b].primary === i)]);
      return `<div class="card"><h2>${lab} archetypes</h2><ul class="clean arrow">${counts.map(([a, ts]) => {
        const top = ts.sort((x, y) => y.blocks[b].members[a.idx] - x.blocks[b].members[a.idx]).slice(0, 3);
        return `<li><b>${esc(a.name)}</b> <span class="muted small">${ts.length} teams</span><br><span class="small muted">${top.map((t) => `<a href="${link("team/" + t.id)}">${esc(teamName(t))}</a>`).join(", ")}</span></li>`;
      }).join("")}</ul></div>`;
    }).join("");
  }

  function styleMap(el, xk, yk, hl, q) {
    const [xb, xi] = xk.split(":"), [yb, yi] = yk.split(":");
    const W = el.clientWidth, H = Math.max(320, Math.min(560, W * 0.62));
    const m = { l: 18, r: 18, t: 22, b: 30 };
    const teams = state.data.teams;
    const xs = teams.map((t) => t.blocks[xb].scores[xi]), ys = teams.map((t) => t.blocks[yb].scores[yi]);
    const lim = Math.max(2.5, ...xs.map(Math.abs), ...ys.map(Math.abs)) * 1.05;
    const sx = (v) => m.l + ((v + lim) / (2 * lim)) * (W - m.l - m.r);
    const sy = (v) => H - m.b - ((v + lim) / (2 * lim)) * (H - m.t - m.b);
    const fx = M(xb).factors[xi], fy = M(yb).factors[yi];
    const [hb, hi] = hl ? hl.split(":") : [null, null];
    let dots = "", labels = "";
    const order = teams.map((t, i) => i).sort((a, b) => {
      const ha = hb && teams[a].blocks[hb].primary == hi, hb2 = hb && teams[b].blocks[hb].primary == hi;
      return ha - hb2;
    });
    for (const i of order) {
      const t = teams[i];
      const isH = hb && t.blocks[hb].primary == hi;
      const isQ = q && (t.name.toLowerCase().includes(q) || (t.abbr || "").toLowerCase() === q);
      dots += `<circle class="dotm${isH ? " hl" : ""}${isQ ? " sel" : ""}" data-i="${i}" cx="${sx(xs[i]).toFixed(1)}" cy="${sy(ys[i]).toFixed(1)}" r="${isQ ? 7 : isH ? 5.5 : 4.5}"/>`;
      if (isQ) labels += `<text x="${sx(xs[i]) + 9}" y="${sy(ys[i]) + 4}" style="font-size:12px;font-weight:600;fill:var(--text)">${esc(teamName(t))}</text>`;
    }
    el.innerHTML = `<svg width="${W}" height="${H}" role="img" aria-label="Scatter of teams by ${esc(fx.name)} and ${esc(fy.name)}">
      <g class="axis"><line x1="${sx(0)}" x2="${sx(0)}" y1="${m.t}" y2="${H - m.b}"/><line x1="${m.l}" x2="${W - m.r}" y1="${sy(0)}" y2="${sy(0)}"/></g>
      <text x="${m.l}" y="${H - 8}" style="font-size:12px">← ${esc(fx.low)}</text>
      <text x="${W - m.r}" y="${H - 8}" text-anchor="end" style="font-size:12px">${esc(fx.high)} →</text>
      <text x="${sx(0) + 6}" y="${m.t - 6}" style="font-size:12px">↑ ${esc(fy.high)}</text>
      <text x="${sx(0) + 6}" y="${H - m.b - 6}" style="font-size:12px">↓ ${esc(fy.low)}</text>
      ${dots}${labels}</svg>`;
    const svg = el.querySelector("svg");
    svg.onmousemove = (e) => {
      const c = e.target.closest("circle"); if (!c) return hideTip();
      const t = teams[c.dataset.i];
      showTip(`<b>${esc(t.name)}</b> · ${esc(t.conf || "")}<br>O: ${esc(arch("offense", t.blocks.offense.primary).name)}<br>D: ${esc(arch("defense", t.blocks.defense.primary).name)}<br>${esc(fx.name)}: ${ord(t.blocks[xb].pct[xi] * 100)} pct<br>${esc(fy.name)}: ${ord(t.blocks[yb].pct[yi] * 100)} pct<br>Adj. margin ${fmt(t.adj_em)} (#${t.rank})`, e);
    };
    svg.onmouseleave = hideTip;
    svg.onclick = (e) => { const c = e.target.closest("circle"); if (c) location.hash = link("team/" + teams[c.dataset.i].id); };
  }

  // ---------------------------------------------------------------- teams table
  function teams() {
    app.innerHTML = `
      <div class="section-head"><h1>Teams</h1><span class="muted small">Ranked by adjusted efficiency margin (points per 100 possessions vs. an average D-I team, neutral court).</span></div>
      <div class="map-controls">
        <input type="search" id="tq" placeholder="Search teams or conferences…" style="flex:1;min-width:160px">
        <select id="tconf"><option value="">All conferences</option></select>
        <select id="tarch"><option value="">All archetypes</option></select>
      </div>
      <div class="card tbl-wrap" style="padding:0"><table id="ttab"></table></div>`;
    const confs = [...new Set(state.data.teams.map((t) => t.conf).filter(Boolean))].sort();
    $("#tconf").innerHTML += confs.map((c) => `<option>${esc(c)}</option>`).join("");
    $("#tarch").innerHTML += BLOCKS.map(([b, lab]) => `<optgroup label="${lab}">${M(b).archetypes.map((a, i) => `<option value="${b}:${i}">${esc(a.name)}</option>`).join("")}</optgroup>`).join("");
    const cols = [
      ["rank", "#", (t) => t.rank, "r"],
      ["name", "Team", (t) => t.name],
      ["conf", "Conf", (t) => t.conf || ""],
      ["adj_em", "Adj EM", (t) => t.adj_em, "r"],
      ["adj_o", "Adj O", (t) => t.adj_o, "r"],
      ["adj_d", "Adj D", (t) => t.adj_d, "r"],
      ["tempo", "Tempo", (t) => t.tempo, "r"],
      ["o", "Offense identity", (t) => arch("offense", t.blocks.offense.primary).name],
      ["d", "Defense identity", (t) => arch("defense", t.blocks.defense.primary).name],
      ["p", "Personnel", (t) => arch("roster", t.blocks.roster.primary).name],
      ["c", "Confidence", (t) => t.confidence.score, "r"],
    ];
    let sortK = "rank", asc = true;
    const draw = () => {
      const q = $("#tq").value.trim().toLowerCase(), cf = $("#tconf").value, ak = $("#tarch").value;
      let rows = state.data.teams.filter((t) => (!q || t.name.toLowerCase().includes(q) || (t.conf || "").toLowerCase().includes(q)) && (!cf || t.conf === cf));
      if (ak) { const [b, i] = ak.split(":"); rows = rows.filter((t) => t.blocks[b].primary == i); }
      const c = cols.find((x) => x[0] === sortK);
      rows.sort((a, b) => { const va = c[2](a), vb = c[2](b); return (va > vb ? 1 : va < vb ? -1 : 0) * (asc ? 1 : -1); });
      $("#ttab").innerHTML = `<thead><tr>${cols.map(([k, l, , cl]) => `<th data-k="${k}" class="${cl || ""} ${k === sortK ? "sorted" + (asc ? " asc" : "") : ""}">${l}</th>`).join("")}</tr></thead>
        <tbody>${rows.map((t) => `<tr>
          <td class="r num">${t.rank}</td>
          <td><a class="team-cell" href="${link("team/" + t.id)}">${logo(t)}${esc(t.name)}</a></td>
          <td class="muted">${esc(t.conf || "")}</td>
          <td class="r num"><b>${fmt(t.adj_em)}</b></td><td class="r num">${fmt(t.adj_o)}</td><td class="r num">${fmt(t.adj_d)}</td><td class="r num">${fmt(t.tempo)}</td>
          <td>${archTag(t, "offense", "o")}</td><td>${archTag(t, "defense", "d")}</td><td>${archTag(t, "roster", "r")}</td>
          <td class="r"><span class="conf-badge conf-${t.confidence.level}">${t.confidence.level}</span></td></tr>`).join("")}</tbody>`;
    };
    $("#ttab").onclick = (e) => { const th = e.target.closest("th"); if (!th) return; const k = th.dataset.k; if (k === sortK) asc = !asc; else { sortK = k; asc = ["rank", "name", "conf", "adj_d", "o", "d", "p"].includes(k); } draw(); };
    ["tq", "tconf", "tarch"].forEach((id) => ($("#" + id).oninput = draw));
    draw();
  }

  // ---------------------------------------------------------------- team identity card
  function slider(f, score, sd, pct, strong, score2) {
    const lo = Phi(score - sd) * 100, hi = Phi(score + sd) * 100;
    const p = pct * 100;
    const extra = score2 != null ? `<span class="pt b" style="left:${(Phi(score2) * 100).toFixed(1)}%" title="Recent form"></span>` : "";
    return `<div class="slider${strong ? " strong" : ""}">
      <div class="lab"><b>${esc(f.name)}</b><span class="pct num">${ord(p)} pct</span></div>
      <div class="track"><span class="mid"></span><span class="band" style="left:${lo.toFixed(1)}%;width:${Math.max(hi - lo, 1).toFixed(1)}%"></span>${extra}<span class="pt" style="left:${Phi(score) * 100}%"></span></div>
      <div class="poles"><span>${esc(f.low)}</span><span>${esc(f.high)}</span></div></div>`;
  }

  function idCard(t, b, lab) {
    const B = t.blocks[b], a = arch(b, B.primary), a2 = arch(b, B.secondary);
    const p1 = B.members[B.primary], p2 = B.members[B.secondary];
    return `<div class="id-card" style="--c:${b === "offense" ? "var(--hot)" : b === "defense" ? "var(--accent)" : "var(--text-3)"}">
      <div class="kind">${lab} identity</div>
      <div class="arch">${esc(a.name)}</div>
      <div class="small muted">${Math.round(p1 * 100)}% match${p2 > 0.12 ? ` · secondary: <b>${esc(a2.name)}</b> (${Math.round(p2 * 100)}%)` : ""}</div>
      <div class="memb"><i style="width:${p1 * 100}%"></i><i style="width:${p2 * 100}%"></i></div>
      <p class="desc">${esc(a.desc)}</p></div>`;
  }

  function team(id) {
    const t = state.byId[id];
    if (!t) { app.innerHTML = `<p>Team not found for this season. <a href="${link("teams")}">All teams</a></p>`; return; }
    const ev = (t.evidence || []).map((e) => `<tr><td>${esc(e.label)}</td><td class="r num">${esc(e.value)}</td><td class="r num muted">${esc(e.avg)}</td><td><span class="pbar"><i style="width:${e.pct}%"></i></span> <span class="small muted num">${ord(e.pct)}</span></td></tr>`).join("");
    const strongSet = new Set((t.traits || []).map((x) => x.block + ":" + x.idx));
    app.innerHTML = `
      <div class="card">
        <div class="team-head">
          ${logo(t, "logo-lg")}
          <div class="meta">
            <h1 style="margin:0">${esc(t.name)}</h1>
            <div class="muted">${esc(t.conf || "")} · ${t.games} D-I games · <span class="conf-badge conf-${t.confidence.level}" title="${esc(t.confidence.notes.join(" · "))}">${t.confidence.level} confidence</span></div>
          </div>
          <div class="ratings">
            <div class="rating"><span>Adj EM</span><b class="num">${fmt(t.adj_em)}</b><span>#${t.rank}</span></div>
            <div class="rating"><span>Adj O</span><b class="num">${fmt(t.adj_o)}</b><span>#${t.rank_o}</span></div>
            <div class="rating"><span>Adj D</span><b class="num">${fmt(t.adj_d)}</b><span>#${t.rank_d}</span></div>
            <div class="rating"><span>Tempo</span><b class="num">${fmt(t.tempo)}</b><span>poss/40</span></div>
          </div>
        </div>
        <p style="margin:14px 0 0;font-size:16px">${esc(t.headline)}</p>
        <div class="identity">${BLOCKS.map(([b, lab]) => idCard(t, b, lab)).join("")}</div>
      </div>
      <div class="section grid g2">
        <div class="card"><h2>Strengths</h2><ul class="clean plus">${t.strengths.map((s) => `<li>${esc(s)}</li>`).join("") || "<li class='muted'>Nothing stands out yet.</li>"}</ul></div>
        <div class="card"><h2>Vulnerabilities</h2><ul class="clean minus">${t.weaknesses.map((s) => `<li>${esc(s)}</li>`).join("") || "<li class='muted'>No clear weak spots yet.</li>"}</ul></div>
      </div>
      <div class="section grid g2">
        <div class="card"><h2>Matchup implications</h2>
          <h3 style="margin-top:8px">Likely to like facing</h3><ul class="clean arrow">${t.matchups.favorable.map((s) => `<li>${esc(s)}</li>`).join("") || "<li class='muted'>—</li>"}</ul>
          <h3 style="margin-top:14px">Watch out for</h3><ul class="clean arrow">${t.matchups.risky.map((s) => `<li>${esc(s)}</li>`).join("") || "<li class='muted'>—</li>"}</ul>
          <p class="note" style="margin-top:12px">These come from rules for now. Step 2 replaces them with interactions learned from game results. <a href="${link("compare/" + t.id)}">Compare against a specific opponent →</a></p>
        </div>
        <div class="card"><h2>Recent changes & context</h2>
          <ul class="clean warn">${t.changes.map((s) => `<li>${esc(s)}</li>`).join("") || "<li class='muted'>No significant style shift in recent games.</li>"}</ul>
          <ul class="clean arrow" style="margin-top:10px">${t.context.map((s) => `<li>${esc(s)}</li>`).join("")}</ul>
        </div>
      </div>
      <div class="section grid g3">${BLOCKS.map(([b, lab]) => `<div class="card"><h2>${lab} dimensions</h2><p class="note" style="margin-top:-2px">Percentile vs. all team-seasons. The band shows uncertainty${t.recent ? "; the orange dot is the last ~8 games" : ""}. ● marks a signature trait.</p><div class="sliders">${M(b).factors.map((f, i) => slider(f, t.blocks[b].scores[i], t.blocks[b].sd[i], t.blocks[b].pct[i], strongSet.has(b + ":" + i), t.recent ? t.recent[b][i] : null)).join("")}</div></div>`).join("")}</div>
      <div class="section card"><h2>Supporting evidence</h2><p class="note">Opponent- and venue-adjusted stats behind the identity, compared with the D-I average this season.</p>
        <div class="tbl-wrap"><table class="evidence"><thead><tr><th>Stat</th><th class="r">${esc(teamName(t))}</th><th class="r">D-I avg</th><th>Percentile</th></tr></thead><tbody>${ev}</tbody></table></div></div>`;
  }

  // ---------------------------------------------------------------- compare
  function combo(el, onPick, initial) {
    el.innerHTML = `<div class="combo"><input type="text" placeholder="Type a team…" value="${initial ? esc(initial.name) : ""}"><div class="list"></div></div>`;
    const inp = el.querySelector("input"), list = el.querySelector(".list");
    const render = () => {
      const q = inp.value.trim().toLowerCase();
      const ts = state.data.teams.filter((t) => !q || t.name.toLowerCase().includes(q)).slice(0, 40);
      list.innerHTML = ts.map((t) => `<div class="opt" data-id="${t.id}">${logo(t)}${esc(t.name)} <span class="muted small">#${t.rank}</span></div>`).join("");
      list.classList.add("open");
    };
    inp.onfocus = () => { inp.select(); render(); };
    inp.oninput = render;
    inp.onblur = () => setTimeout(() => list.classList.remove("open"), 150);
    list.onmousedown = (e) => { const o = e.target.closest(".opt"); if (o) { onPick(o.dataset.id); list.classList.remove("open"); } };
  }

  function compare(a, b) {
    const ts = state.data.teams;
    const A = state.byId[a] || ts[0], B = state.byId[b] || ts[1];
    app.innerHTML = `
      <div class="section-head"><h1>Matchup compare</h1><span class="muted small">Where the two styles meet: each offense against the other's defense.</span></div>
      <div class="grid g2" style="margin-bottom:16px"><div id="ca"></div><div id="cb"></div></div>
      <div id="cout"></div>`;
    const go = (x, y) => (location.hash = link(`compare/${x}/${y}`));
    combo($("#ca"), (id) => go(id, B.id), A);
    combo($("#cb"), (id) => go(A.id, id), B);
    // baseline expected margin from quality only (neutral court)
    const poss = (A.tempo + B.tempo) / 2;
    const marg = (A.adj_em - B.adj_em) * poss / 100;
    const pA = Phi(marg / 11);
    const clash = (O, D) => state.model.clash.map((c) => {
      const o0 = O.feats[c.off], d0 = D.feats[c.def];
      if (!o0 || !d0) return "";
      const o = [o0[0], c.inv ? 100 - o0[1] : o0[1]], d = [d0[0], c.inv ? 100 - d0[1] : d0[1]];
      // o[1], d[1] = percentile; high offense tendency meets defense that allows (high) or suppresses (low)
      const gap = (o[1] - 50) / 50, allow = (d[1] - 50) / 50;
      const score = gap * allow;
      let verdict = "";
      if (gap > 0.3 && allow > 0.3) verdict = `<span class="edge a">Edge ${esc(teamName(O))}: does it and ${esc(teamName(D))} allows it</span>`;
      else if (gap > 0.3 && allow < -0.3) verdict = `<span class="edge b">Friction: ${esc(teamName(D))} takes this away</span>`;
      else if (gap < -0.3 && allow > 0.3) verdict = `<span class="muted small">${esc(teamName(D))} allows it, but ${esc(teamName(O))} rarely does it</span>`;
      else verdict = `<span class="muted small">Neutral</span>`;
      return { html: `<tr><td><b>${esc(c.label)}</b><br><span class="small muted">${esc(c.why)}</span></td><td class="r num">${ord(o[1])}</td><td class="r num">${ord(d[1])}</td><td>${verdict}</td></tr>`, s: Math.abs(score) };
    }).filter(Boolean).sort((x, y) => y.s - x.s).map((x) => x.html).join("");
    $("#cout").innerHTML = `
      <div class="card">
        <div class="vs">
          <div class="side">${logo(A, "logo-lg")}<div><h2 style="margin:0">${esc(A.name)}</h2><div class="small muted">${esc(arch("offense", A.blocks.offense.primary).name)} · ${esc(arch("defense", A.blocks.defense.primary).name)}</div></div></div>
          <div class="mid">vs</div>
          <div class="side right"><div><h2 style="margin:0">${esc(B.name)}</h2><div class="small muted">${esc(arch("offense", B.blocks.offense.primary).name)} · ${esc(arch("defense", B.blocks.defense.primary).name)}</div></div>${logo(B, "logo-lg")}</div>
        </div>
        <div class="prob"><i style="width:${pA * 100}%"></i><i style="width:${(1 - pA) * 100}%"></i></div>
        <div class="pill-row small" style="justify-content:space-between"><span><b>${Math.round(pA * 100)}%</b> ${esc(teamName(A))}</span><span class="muted">Quality-only baseline, neutral court: ${esc(teamName(marg >= 0 ? A : B))} by ${fmt(Math.abs(marg))} pts in ~${Math.round(poss)} possessions</span><span><b>${Math.round((1 - pA) * 100)}%</b> ${esc(teamName(B))}</span></div>
        <p class="note">This baseline uses team strength only. Style-on-style effects learned from game results are step 2. The tables below show where those effects would come from.</p>
      </div>
      <div class="section grid g2">
        <div class="card"><h2>${esc(teamName(A))} offense vs ${esc(teamName(B))} defense</h2><div class="tbl-wrap"><table class="clash"><thead><tr><th>Battle</th><th class="r">O tendency</th><th class="r">D allows</th><th>Read</th></tr></thead><tbody>${clash(A, B)}</tbody></table></div></div>
        <div class="card"><h2>${esc(teamName(B))} offense vs ${esc(teamName(A))} defense</h2><div class="tbl-wrap"><table class="clash"><thead><tr><th>Battle</th><th class="r">O tendency</th><th class="r">D allows</th><th>Read</th></tr></thead><tbody>${clash(B, A)}</tbody></table></div></div>
      </div>
      <div class="section grid g3">${BLOCKS.map(([b, lab]) => `<div class="card"><h2>${lab}</h2><p class="note"><span style="color:var(--accent)">●</span> ${esc(teamName(A))} &nbsp; <span style="color:var(--hot)">●</span> ${esc(teamName(B))}</p><div class="sliders">${M(b).factors.map((f, i) => slider(f, A.blocks[b].scores[i], 0, A.blocks[b].pct[i], false, B.blocks[b].scores[i])).join("")}</div></div>`).join("")}</div>`;
  }

  // ---------------------------------------------------------------- style guide
  function styles() {
    const d = state.data;
    const lead = (b, i, dir) => d.teams.slice().sort((x, y) => dir * (y.blocks[b].scores[i] - x.blocks[b].scores[i])).slice(0, 4).map((t) => `<a href="${link("team/" + t.id)}">${esc(teamName(t))}</a>`).join(", ");
    app.innerHTML = `
      <div class="section-head"><h1>Style guide</h1><span class="muted small">Every dimension was found by the data (factor analysis on ${state.model.n_train} team-seasons), then named by a person.</span></div>
      ${BLOCKS.map(([b, lab]) => `
        <section class="section">
          <h2>${lab} dimensions</h2>
          <div class="grid g3">${M(b).factors.map((f, i) => `<div class="card factor-card">
            <h3>${esc(f.name)}</h3><p class="small muted" style="margin:2px 0 6px">${esc(f.desc)}</p>
            <div class="poles2"><span>← ${esc(f.low)}</span><span>${esc(f.high)} →</span></div>
            <div class="loads">${f.loadings.slice(0, 6).map((l) => `<div class="load"><span>${esc(l.label)}</span><span class="bar"><i style="${l.w >= 0 ? `left:50%;width:${Math.min(50, Math.abs(l.w) * 50)}%;background:var(--accent)` : `right:50%;width:${Math.min(50, Math.abs(l.w) * 50)}%;background:var(--hot)`}"></i></span></div>`).join("")}</div>
            <div class="examples"><b>Most:</b> ${lead(b, i, 1)}<br><b>Least:</b> ${lead(b, i, -1)}</div>
          </div>`).join("")}</div>
          <h2 style="margin-top:20px">${lab} archetypes</h2>
          <div class="grid g3">${M(b).archetypes.map((a, i) => {
            const mem = d.teams.filter((t) => t.blocks[b].primary === i).sort((x, y) => y.blocks[b].members[i] - x.blocks[b].members[i]);
            return `<div class="card"><h3>${esc(a.name)}</h3><p class="small muted" style="margin:2px 0 8px">${esc(a.desc)}</p>
              <div class="chips">${a.signature.map((s) => `<span class="tag">${esc(s)}</span>`).join("")}</div>
              <div class="examples"><b>${mem.length} teams this season</b>${mem.length ? ": " + mem.slice(0, 6).map((t) => `<a href="${link("team/" + t.id)}">${esc(teamName(t))}</a>`).join(", ") : ""}</div>
              ${a.history ? `<div class="examples"><b>Historical examples:</b> ${esc(a.history)}</div>` : ""}</div>`;
          }).join("")}</div>
        </section>`).join("")}`;
  }

  // ---------------------------------------------------------------- about
  function about() {
    app.innerHTML = `<div class="prose">${state.model.method_html}</div>`;
  }

  // ---------------------------------------------------------------- boot
  (async () => {
    try {
      [state.index, state.model] = await Promise.all([getJSON("data/index.json"), getJSON("data/model.json")]);
      BLOCKS.forEach(([b]) => M(b).archetypes.forEach((a, i) => (a.idx = i)));
      $("#season").innerHTML = state.index.seasons.slice().reverse().map((s) => `<option value="${s}">${s - 1}–${String(s).slice(2)}</option>`).join("");
      $("#season").onchange = async (e) => {
        await loadSeason(Number(e.target.value));
        const h = location.hash.split("?")[0] || "#/";
        location.hash = h + (state.season !== state.index.current ? `?season=${state.season}` : "");
        route();
      };
      await loadSeason(state.index.current);
      $("#season").value = state.index.current;
      addEventListener("hashchange", route);
      route();
    } catch (e) {
      app.innerHTML = `<p class="muted">Could not load data (${esc(e.message)}).</p>`;
    }
  })();
})();
