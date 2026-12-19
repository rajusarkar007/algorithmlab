// =============================================================================
//  Traffic-Aware Vehicle Routing  --  OPTIMIZED VERSION   (CSE 2202, Lab Test 04A)
// =============================================================================
//  Build :  g++ -O2 -std=c++17 -pthread traffic_opt.cpp -o traffic_opt
//  Run   :  ./traffic_opt key=value ...      (see --help)
//           ./traffic_opt V E T R Nmax seed verbose hotspot K P GAMMA   (old style)
//
//  What is optimized compared with the first version
//  -------------------------------------------------
//   1. CSR adjacency (flat arrays) instead of vector<vector<pair>>   -> cache friendly
//   2. Timestamped Dijkstra: no O(V) fill() per search, heap buffer reused
//   3. Templated edge-cost (one specialised loop per method, no branch per edge)
//   4. Incremental cost: sum w*L^2 and sum w*L kept as two integers (O(path) update)
//   5. A* search with an admissible+consistent heuristic built from cached
//      per-destination shortest-distance / hop-count trees (identical cost optimum)
//   6. Shortest-path baseline and request ordering read from the cached tree
//   7. Exact rip-up skipping: a request is re-routed only if some OTHER request
//      changed its paths since this one was last evaluated (result is identical,
//      only provably useless Dijkstra runs are skipped)
//   8. Seeds can be evaluated in parallel (threads=N)
//
//  New analysis features
//  ---------------------
//   * Frank-Wolfe lower bound of the splittable relaxation -> optimality gap
//   * Gamma sweep (gamma=0,0.001,0.01,0.1), multi-seed mean/std, p95 load, Jain index
//   * Result verifier (paths valid, simple, counts add up, loads match)
//   * CSV export
//
//  fast=0 switches off items 5 and 6 and reproduces the original program exactly.
// =============================================================================
#include <bits/stdc++.h>
using namespace std;
typedef long long ll;

static const ll INF = LLONG_MAX / 4;
static const char* NAMES[4] = {"Shortest-path", "Greedy-balance", "Proposed", "Random-path"};

// =============================================================================
//  1. Configuration and command line
// =============================================================================
struct Config {
    int V = 200, E = 600, T = 5, R = 50, Nmax = 20;
    ll seed = 1;
    int seeds = 1;          // number of independent seeds (seed, seed+1, ...)
    int threads = 1;        // worker threads over seeds
    bool verbose = false;   // print paths and loads of the proposed method
    int hot = 60;           // percent of hotspot requests (0 = uniform traffic)
    int K = 8, P = 3;       // batches per request, rip-up passes
    vector<double> gammas = {0.1};
    int fw = 0;             // Frank-Wolfe iterations (0 = off)
    bool fast = true;       // A* + destination caches
    bool check = true;      // verify every solution
    string csv, dump;
};

static void usage() {
    puts("Usage: traffic_opt [key=value ...]");
    puts("  V=200 E=600        vertices / edges");
    puts("  T=5 R=50 N=20      time steps, requests per step, max cars per request");
    puts("  seed=1 seeds=1     first seed and number of seeds");
    puts("  threads=1          parallel workers over seeds");
    puts("  hot=60             percent of hotspot requests (0 = uniform)");
    puts("  K=8 P=3            batches per request, rip-up passes");
    puts("  gamma=0.1          nt coefficient; list allowed: gamma=0,0.01,0.1");
    puts("  fw=0               Frank-Wolfe iterations for a lower bound (0 = off)");
    puts("  fast=1             1 = A* + caches, 0 = original search (same results as v1)");
    puts("  check=1            verify every solution");
    puts("  verbose=0          1 = print paths and road loads of the proposed method");
    puts("  csv=file.csv       append per-seed results to a CSV file");
    puts("  dump=file.txt      write the generated instance of the first seed");
    puts("Old style also works: traffic_opt V E T R Nmax seed verbose hotspot K P GAMMA [dump]");
}

static vector<string> splitStr(const string& s, char ch) {
    vector<string> out;
    string cur;
    for (char c : s) {
        if (c == ch) { out.push_back(cur); cur.clear(); }
        else cur += c;
    }
    out.push_back(cur);
    return out;
}

static bool parseBool(const string& v) {
    return v == "1" || v == "true" || v == "yes" || v == "on";
}

static bool validate(const Config& c) {
    if (c.V < 2 || c.E < c.V - 1 || c.T < 1 || c.R < 1 || c.Nmax < 1 || c.K < 1 || c.P < 0 ||
        c.seeds < 1 || c.threads < 1 || c.hot < 0 || c.hot > 100 || c.gammas.empty()) {
        fprintf(stderr, "invalid parameter combination (need V>=2, E>=V-1, T,R,N,K>=1, ...)\n");
        return false;
    }
    for (double g : c.gammas)
        if (g < 0) { fprintf(stderr, "gamma must be >= 0\n"); return false; }
    return true;
}

static bool parseArgs(int argc, char** argv, Config& c) {
    if (argc > 1 && (string(argv[1]) == "-h" || string(argv[1]) == "--help")) return false;
    bool kv = argc > 1 && string(argv[1]).find('=') != string::npos;
    if (!kv) {  // legacy positional form
        auto num = [&](int i, double def) { return argc > i ? atof(argv[i]) : def; };
        c.V = (int)num(1, c.V);
        c.E = (int)num(2, c.E);
        c.T = (int)num(3, c.T);
        c.R = (int)num(4, c.R);
        c.Nmax = (int)num(5, c.Nmax);
        c.seed = argc > 6 ? atoll(argv[6]) : c.seed;
        c.verbose = num(7, 0) != 0;
        c.hot = num(8, 1) != 0 ? 60 : 0;
        c.K = (int)num(9, c.K);
        c.P = (int)num(10, c.P);
        if (argc > 11) c.gammas = {atof(argv[11])};
        if (argc > 12) c.dump = argv[12];
        return validate(c);
    }
    for (int i = 1; i < argc; i++) {
        string a = argv[i];
        size_t p = a.find('=');
        if (p == string::npos) { fprintf(stderr, "bad argument: %s\n", a.c_str()); return false; }
        string k = a.substr(0, p), v = a.substr(p + 1);
        if (k == "V") c.V = stoi(v);
        else if (k == "E") c.E = stoi(v);
        else if (k == "T") c.T = stoi(v);
        else if (k == "R") c.R = stoi(v);
        else if (k == "N") c.Nmax = stoi(v);
        else if (k == "seed") c.seed = stoll(v);
        else if (k == "seeds") c.seeds = stoi(v);
        else if (k == "threads") c.threads = stoi(v);
        else if (k == "hot") c.hot = stoi(v);
        else if (k == "K") c.K = stoi(v);
        else if (k == "P") c.P = stoi(v);
        else if (k == "fw") c.fw = stoi(v);
        else if (k == "fast") c.fast = parseBool(v);
        else if (k == "check") c.check = parseBool(v);
        else if (k == "verbose") c.verbose = parseBool(v);
        else if (k == "csv") c.csv = v;
        else if (k == "dump") c.dump = v;
        else if (k == "gamma") {
            c.gammas.clear();
            for (auto& s : splitStr(v, ',')) c.gammas.push_back(stod(s));
        } else { fprintf(stderr, "unknown key: %s\n", k.c_str()); return false; }
    }
    return validate(c);
}

// =============================================================================
//  2. Random generator and instance generation
// =============================================================================
struct Gen {
    mt19937_64 rng;
    explicit Gen(ll seed) { rng.seed(seed); }
    ll rnd(ll lo, ll hi) { return lo + (ll)(rng() % (unsigned long long)(hi - lo + 1)); }
};

struct Request { int n, s, d; };
struct Assign { vector<int> edges; int cnt; };

// Graph in CSR form.  Edge ids are 0..E-1, every edge appears in two adjacency slots.
struct Graph {
    int V = 0, E = 0;
    vector<int> eu, ev, w;      // endpoints and integer length 1..100
    vector<int> off, to, eid;   // CSR: neighbours of u are to[off[u]..off[u+1])

    void buildCSR() {
        off.assign(V + 1, 0);
        for (int e = 0; e < E; e++) { off[eu[e] + 1]++; off[ev[e] + 1]++; }
        for (int v = 0; v < V; v++) off[v + 1] += off[v];
        to.assign(2 * E, 0);
        eid.assign(2 * E, 0);
        vector<int> pos(off.begin(), off.end() - 1);
        for (int e = 0; e < E; e++) {   // same adjacency order as the first version
            int u = eu[e], v = ev[e];
            to[pos[u]] = v; eid[pos[u]++] = e;
            to[pos[v]] = u; eid[pos[v]++] = e;
        }
    }
};

static Graph genGraph(Gen& gen, int V, int E) {
    Graph g;
    g.V = V;
    ll maxE = (ll)V * (V - 1) / 2;
    E = (int)min<ll>(max<ll>(E, V - 1), maxE);
    unordered_set<ll> used;
    used.reserve((size_t)E * 2);
    auto addEdge = [&](int u, int v) {
        if (u > v) swap(u, v);
        used.insert((ll)u * V + v);
        g.eu.push_back(u);
        g.ev.push_back(v);
        g.w.push_back((int)gen.rnd(1, 100));
    };
    for (int i = 1; i < V; i++) addEdge((int)gen.rnd(0, i - 1), i);   // random spanning tree
    while ((int)g.eu.size() < E) {                                    // extra random edges
        int u = (int)gen.rnd(0, V - 1), v = (int)gen.rnd(0, V - 1);
        if (u == v) continue;
        if (used.count((ll)min(u, v) * V + max(u, v))) continue;
        addEdge(u, v);
    }
    g.E = (int)g.eu.size();
    g.buildCSR();
    return g;
}

static vector<Request> genRequests(Gen& gen, const Graph& g, int R, int Nmax, int hot) {
    vector<Request> reqs;
    reqs.reserve(R);
    int H = max(2, g.V / 20);
    for (int i = 0; i < R; i++) {
        int s, d;
        do {
            if (hot > 0 && gen.rnd(0, 99) < hot) {
                s = (int)gen.rnd(0, H - 1);
                d = (int)gen.rnd(g.V - H, g.V - 1);
            } else {
                s = (int)gen.rnd(0, g.V - 1);
                d = (int)gen.rnd(0, g.V - 1);
            }
        } while (s == d);
        reqs.push_back({(int)gen.rnd(1, Nmax), s, d});
    }
    return reqs;
}

// =============================================================================
//  3. Instance with lazily built per-destination caches
// =============================================================================
//  wd[v]  : weighted shortest distance v -> d          (gives A* bound for the proposed method)
//  par[v] : edge from v towards d on a shortest path   (gives the shortest-path baseline)
//  hop[v] : minimum number of roads from v to d        (gives A* bound for greedy balancing)
struct DestInfo {
    vector<int> wd, par, hop;
    bool hasW = false, hasH = false;
};

struct Instance {
    Graph g;
    mutable vector<unique_ptr<DestInfo>> cache;
    mutable double buildMs = 0;

    void init() { cache.clear(); cache.resize(g.V); }

    DestInfo& slot(int d) const {
        if (!cache[d]) cache[d].reset(new DestInfo());
        return *cache[d];
    }

    const DestInfo& wInfo(int d) const {
        DestInfo& di = slot(d);
        if (di.hasW) return di;
        auto t0 = chrono::steady_clock::now();
        di.wd.assign(g.V, INT_MAX);
        di.par.assign(g.V, -1);
        priority_queue<pair<int, int>, vector<pair<int, int>>, greater<>> pq;
        di.wd[d] = 0;
        pq.push({0, d});
        while (!pq.empty()) {
            auto [du, u] = pq.top();
            pq.pop();
            if (du > di.wd[u]) continue;
            for (int k = g.off[u]; k < g.off[u + 1]; k++) {
                int v = g.to[k], e = g.eid[k];
                int nd = du + g.w[e];
                if (nd < di.wd[v]) { di.wd[v] = nd; di.par[v] = e; pq.push({nd, v}); }
            }
        }
        di.hasW = true;
        buildMs += chrono::duration<double, milli>(chrono::steady_clock::now() - t0).count();
        return di;
    }

    const DestInfo& hInfo(int d) const {
        DestInfo& di = slot(d);
        if (di.hasH) return di;
        auto t0 = chrono::steady_clock::now();
        di.hop.assign(g.V, INT_MAX);
        vector<int> q;
        q.reserve(g.V);
        di.hop[d] = 0;
        q.push_back(d);
        for (size_t qi = 0; qi < q.size(); qi++) {
            int u = q[qi];
            for (int k = g.off[u]; k < g.off[u + 1]; k++) {
                int v = g.to[k];
                if (di.hop[v] == INT_MAX) { di.hop[v] = di.hop[u] + 1; q.push_back(v); }
            }
        }
        di.hasH = true;
        buildMs += chrono::duration<double, milli>(chrono::steady_clock::now() - t0).count();
        return di;
    }
};

// =============================================================================
//  4. Router: load bookkeeping, Dijkstra / A*, batch routing
// =============================================================================
struct Stats { ll searches = 0, pops = 0, skipped = 0; };

//  mode 0 shortest-path | mode 1 greedy load balancing | mode 2 proposed | mode 3 random-path
struct Router {
    const Instance& in;
    const Graph& g;
    bool fast;
    mt19937_64& rrng;
    ll pen = 0;                         // round(1000 * gamma * nt) of the current time step
    vector<ll> L;                       // cars per road
    ll sumWL2 = 0, sumWL = 0;           // sum w*L^2 and sum w*L (kept incrementally)
    vector<ll> dist, rc;
    vector<int> pe;
    vector<unsigned> stamp;
    unsigned cur = 0;
    vector<pair<ll, int>> heap;
    Stats st;

    Router(const Instance& inst, bool fast_, mt19937_64& rr)
        : in(inst), g(inst.g), fast(fast_), rrng(rr), L(g.E, 0), dist(g.V), rc(g.E, 1), pe(g.V),
          stamp(g.V, 0) {
        heap.reserve((size_t)4 * g.V);
    }

    void reset(ll penalty) {
        fill(L.begin(), L.end(), 0);
        sumWL2 = sumWL = 0;
        pen = penalty;
        st = Stats();
    }

    // cost scaled by 1000: 1000 * sum w*L^2 + pen * sum w*L
    ll cost() const { return sumWL2 * 1000 + pen * sumWL; }

    void apply(const vector<int>& edges, int c) {
        for (int e : edges) {
            ll l = L[e], w = g.w[e];
            sumWL2 += w * ((l + c) * (l + c) - l * l);
            sumWL += w * c;
            L[e] = l + c;
        }
    }

    template <int MODE>
    ll searchT(int s, int d, int c, vector<int>& path, const vector<int>* hv, ll hmul) {
        ++st.searches;
        if (++cur == 0) { fill(stamp.begin(), stamp.end(), 0); cur = 1; }
        if constexpr (MODE == 3)
            for (int e = 0; e < g.E; e++) rc[e] = 1 + (ll)(rrng() % 100);
        auto h = [&](int v) -> ll { return hv ? (ll)(*hv)[v] * hmul : 0; };
        auto ecost = [&](int e) -> ll {
            if constexpr (MODE == 0) return g.w[e];
            else if constexpr (MODE == 1) return (ll)c * (2 * L[e] + c);
            else if constexpr (MODE == 2) return (ll)g.w[e] * ((ll)c * (2 * L[e] + c) * 1000 + (ll)c * pen);
            else return rc[e];
        };
        heap.clear();
        stamp[s] = cur;
        dist[s] = 0;
        pe[s] = -1;
        heap.push_back({h(s), s});
        while (!heap.empty()) {
            pop_heap(heap.begin(), heap.end(), greater<>());
            auto [f, u] = heap.back();
            heap.pop_back();
            ll du = dist[u];
            if (f > du + h(u)) continue;    // stale entry
            ++st.pops;
            if (u == d) break;
            for (int k = g.off[u]; k < g.off[u + 1]; k++) {
                int v = g.to[k], e = g.eid[k];
                ll nd = du + ecost(e);
                if (stamp[v] != cur || nd < dist[v]) {
                    stamp[v] = cur;
                    dist[v] = nd;
                    pe[v] = e;
                    heap.push_back({nd + h(v), v});
                    push_heap(heap.begin(), heap.end(), greater<>());
                }
            }
        }
        path.clear();
        for (int v = d; v != s;) {
            int e = pe[v];
            path.push_back(e);
            v = g.eu[e] ^ g.ev[e] ^ v;
        }
        reverse(path.begin(), path.end());
        return dist[d];
    }

    ll search(int s, int d, int mode, int c, vector<int>& path) {
        const vector<int>* hv = nullptr;
        ll hmul = 0;
        if (fast) {
            if (mode == 1) { hv = &in.hInfo(d).hop; hmul = (ll)c * c; }
            else if (mode == 2) { hv = &in.wInfo(d).wd; hmul = (ll)c * c * 1000 + (ll)c * pen; }
        }
        switch (mode) {
            case 0: return searchT<0>(s, d, c, path, hv, hmul);
            case 1: return searchT<1>(s, d, c, path, hv, hmul);
            case 2: return searchT<2>(s, d, c, path, hv, hmul);
            default: return searchT<3>(s, d, c, path, hv, hmul);
        }
    }

    // weighted shortest distance s -> d (used for ordering requests)
    ll shortestDist(int s, int d) {
        if (fast) return in.wInfo(d).wd[s];
        vector<int> tmp;
        return search(s, d, 0, 1, tmp);
    }

    vector<Assign> route(const Request& r, int mode, int K) {
        vector<Assign> res;
        vector<int> path;
        if (mode == 0) {
            if (fast) {     // read the path from the cached shortest-path tree of d
                const DestInfo& di = in.wInfo(r.d);
                int v = r.s;
                ++st.searches;
                while (v != r.d) {
                    int e = di.par[v];
                    path.push_back(e);
                    v = g.eu[e] ^ g.ev[e] ^ v;
                }
            } else {
                search(r.s, r.d, 0, r.n, path);
            }
            apply(path, r.n);
            res.push_back({path, r.n});
            return res;
        }
        res.reserve(K);
        int b = (r.n + K - 1) / K, rem = r.n;
        while (rem > 0) {
            int c = min(b, rem);
            search(r.s, r.d, mode, c, path);
            apply(path, c);
            res.push_back({path, c});
            rem -= c;
        }
        return res;
    }
};

static bool sameAssign(const vector<Assign>& a, const vector<Assign>& b) {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); i++)
        if (a[i].cnt != b[i].cnt || a[i].edges != b[i].edges) return false;
    return true;
}

// =============================================================================
//  5. The four routing methods
// =============================================================================
//  method 0 shortest-path, 1 greedy-balance, 2 proposed (marginal cost + rip-up), 3 random-path
static vector<vector<Assign>> runMethod(Router& rt, const vector<Request>& reqs, int method,
                                        const Config& cfg) {
    int R = (int)reqs.size();
    vector<vector<Assign>> asg(R);
    if (method != 2) {
        int mode = method == 0 ? 0 : (method == 1 ? 1 : 3);
        for (int i = 0; i < R; i++) asg[i] = rt.route(reqs[i], mode, cfg.K);
        return asg;
    }
    // 1. order: heaviest n * shortest distance first
    vector<int> ord(R);
    vector<ll> key(R);
    for (int i = 0; i < R; i++) {
        ord[i] = i;
        key[i] = reqs[i].n * rt.shortestDist(reqs[i].s, reqs[i].d);
    }
    sort(ord.begin(), ord.end(), [&](int a, int b) { return key[a] > key[b]; });
    // 2-3. split in batches, route every batch on its marginal cost
    for (int i : ord) asg[i] = rt.route(reqs[i], 2, cfg.K);
    // 4. rip-up and reroute.  version counts accepted path changes; evalAt[i] is the version
    //    seen when request i was last evaluated.  If nobody else changed since, re-routing i
    //    would reproduce the same result, so it is skipped (exact, not a heuristic).
    ll version = 0;
    vector<ll> evalAt(R, -1);
    for (int pass = 0; pass < cfg.P; pass++) {
        bool improved = false;
        for (int i : ord) {
            if (evalAt[i] == version) { ++rt.st.skipped; continue; }
            ll before = rt.cost();
            for (auto& a : asg[i]) rt.apply(a.edges, -a.cnt);
            vector<Assign> na = rt.route(reqs[i], 2, cfg.K);
            if (rt.cost() > before) {                       // worse: undo
                for (auto& a : na) rt.apply(a.edges, -a.cnt);
                for (auto& a : asg[i]) rt.apply(a.edges, a.cnt);
            } else {                                        // not worse: keep
                if (rt.cost() < before) improved = true;
                if (!sameAssign(na, asg[i])) ++version;
                asg[i] = move(na);
            }
            evalAt[i] = version;
        }
        if (!improved) break;
    }
    return asg;
}

// =============================================================================
//  6. Metrics and verification
// =============================================================================
struct Metrics {
    double dist = 0, mx = 0, avg = 0, var = 0, p95 = 0, jain = 0, wl2 = 0, cost = 0, ms = 0;
    double pops = 0, searches = 0, skipped = 0;
    void add(const Metrics& o) {
        dist += o.dist; mx += o.mx; avg += o.avg; var += o.var; p95 += o.p95; jain += o.jain;
        wl2 += o.wl2; cost += o.cost; ms += o.ms; pops += o.pops; searches += o.searches;
        skipped += o.skipped;
    }
    void scale(double k) {
        dist *= k; mx *= k; avg *= k; var *= k; p95 *= k; jain *= k; wl2 *= k; cost *= k;
        ms *= k; pops *= k; searches *= k; skipped *= k;
    }
};

static Metrics measure(const Router& rt) {
    const Graph& g = rt.g;
    Metrics m;
    int E = g.E;
    double s1 = 0, sq = 0;
    ll mx = 0;
    for (int e = 0; e < E; e++) {
        s1 += rt.L[e];
        sq += (double)rt.L[e] * rt.L[e];
        mx = max(mx, rt.L[e]);
    }
    double avg = s1 / E, v = 0;
    for (int e = 0; e < E; e++) { double d = rt.L[e] - avg; v += d * d; }
    m.dist = (double)rt.sumWL;
    m.wl2 = (double)rt.sumWL2;
    m.cost = (double)rt.cost() / 1000.0;
    m.mx = (double)mx;
    m.avg = avg;
    m.var = v / E;
    m.jain = sq > 0 ? s1 * s1 / ((double)E * sq) : 1.0;
    vector<ll> tmp = rt.L;
    size_t k = (size_t)ceil(0.95 * E) - 1;
    nth_element(tmp.begin(), tmp.begin() + k, tmp.end());
    m.p95 = (double)tmp[k];
    m.pops = (double)rt.st.pops;
    m.searches = (double)rt.st.searches;
    m.skipped = (double)rt.st.skipped;
    return m;
}

// every assignment must be a simple s->d path, batches must add up to n, loads must match
static bool verify(const Graph& g, const vector<Request>& reqs, const vector<vector<Assign>>& asg,
                   const Router& rt) {
    vector<ll> L(g.E, 0);
    vector<int> mark(g.V, -1);
    int token = 0;
    for (size_t i = 0; i < reqs.size(); i++) {
        int total = 0;
        for (const Assign& a : asg[i]) {
            if (a.cnt <= 0 || a.edges.empty()) return false;
            total += a.cnt;
            int cur = reqs[i].s;
            ++token;
            mark[cur] = token;
            for (int e : a.edges) {
                if (e < 0 || e >= g.E) return false;
                if (g.eu[e] != cur && g.ev[e] != cur) return false;
                cur = g.eu[e] ^ g.ev[e] ^ cur;
                if (mark[cur] == token) return false;      // vertex repeated -> not simple
                mark[cur] = token;
                L[e] += a.cnt;
            }
            if (cur != reqs[i].d) return false;
        }
        if (total != reqs[i].n) return false;
    }
    return L == rt.L;
}

static void report(const Graph& g, const vector<Request>& reqs, const vector<vector<Assign>>& asg,
                   const Router& rt) {
    for (size_t i = 0; i < reqs.size(); i++) {
        printf("  Request %zu: %d cars, %d -> %d\n", i, reqs[i].n, reqs[i].s, reqs[i].d);
        map<vector<int>, int> merged;
        for (const Assign& a : asg[i]) merged[a.edges] += a.cnt;
        for (auto& [edges, cnt] : merged) {
            printf("    %d cars: %d", cnt, reqs[i].s);
            int cur = reqs[i].s;
            for (int e : edges) {
                cur = g.eu[e] ^ g.ev[e] ^ cur;
                printf(" -> %d", cur);
            }
            printf("\n");
        }
    }
    printf("  Road loads (u-v : load):\n");
    for (int e = 0; e < g.E; e++)
        if (rt.L[e]) printf("    %d-%d (w=%d) : %lld\n", g.eu[e], g.ev[e], g.w[e], rt.L[e]);
}

// =============================================================================
//  7. Frank-Wolfe lower bound for the splittable relaxation
// =============================================================================
//  Minimise C(f) = sum w*f^2 + gamma*nt*sum w*f over multicommodity flows.  C is convex, so at
//  any feasible f   C* >= C(f) + grad C(f) . (y - f)   where y is the all-or-nothing solution
//  for the gradient costs.  The best such value over the iterations is a valid lower bound on the
//  true optimum, also for the integer unsplittable problem.
struct FWResult { double lb = 0, ub = 0; int iters = 0; };

struct FWSolver {
    const Graph& g;
    const vector<Request>& reqs;
    double gamma, nt;
    struct Group { int s; vector<int> idx, tgt; };
    vector<Group> groups;
    vector<double> dist;
    vector<int> pe, mark;
    int token = 0;

    FWSolver(const Graph& gr, const vector<Request>& rq, double gm)
        : g(gr), reqs(rq), gamma(gm), nt(0), dist(gr.V), pe(gr.V), mark(gr.V, 0) {
        map<int, int> where;
        for (size_t i = 0; i < reqs.size(); i++) {
            nt += reqs[i].n;
            auto it = where.find(reqs[i].s);
            if (it == where.end()) {
                it = where.emplace(reqs[i].s, (int)groups.size()).first;
                groups.push_back({reqs[i].s, {}, {}});
            }
            groups[it->second].idx.push_back((int)i);
        }
        for (auto& gr2 : groups) {
            set<int> t;
            for (int i : gr2.idx) t.insert(reqs[i].d);
            gr2.tgt.assign(t.begin(), t.end());
        }
    }

    // all-or-nothing: every request sends all its cars along one cheapest path
    void aon(const vector<double>& cost, vector<double>& y) {
        fill(y.begin(), y.end(), 0.0);
        priority_queue<pair<double, int>, vector<pair<double, int>>, greater<>> pq;
        for (auto& gr : groups) {
            ++token;
            for (int t : gr.tgt) mark[t] = token;
            int need = (int)gr.tgt.size();
            fill(dist.begin(), dist.end(), 1e300);
            pq = decltype(pq)();
            dist[gr.s] = 0;
            pe[gr.s] = -1;
            pq.push({0.0, gr.s});
            while (!pq.empty() && need > 0) {
                auto [du, u] = pq.top();
                pq.pop();
                if (du > dist[u]) continue;
                if (mark[u] == token) { mark[u] = 0; --need; }
                for (int k = g.off[u]; k < g.off[u + 1]; k++) {
                    int v = g.to[k], e = g.eid[k];
                    double nd = du + cost[e];
                    if (nd < dist[v]) { dist[v] = nd; pe[v] = e; pq.push({nd, v}); }
                }
            }
            for (int i : gr.idx) {
                int v = reqs[i].d;
                while (v != gr.s) {
                    int e = pe[v];
                    y[e] += reqs[i].n;
                    v = g.eu[e] ^ g.ev[e] ^ v;
                }
            }
        }
    }

    double objective(const vector<double>& f) const {
        double c = 0;
        for (int e = 0; e < g.E; e++) c += g.w[e] * f[e] * (f[e] + gamma * nt);
        return c;
    }

    FWResult solve(int iters) {
        int E = g.E;
        vector<double> f(E), y(E), cost(E);
        for (int e = 0; e < E; e++) cost[e] = g.w[e];
        aon(cost, f);                                       // start from shortest paths
        FWResult r;
        for (int k = 0; k < iters; k++) {
            for (int e = 0; e < E; e++) cost[e] = g.w[e] * (2 * f[e] + gamma * nt);
            aon(cost, y);
            double gap = 0, num = 0, den = 0;
            for (int e = 0; e < E; e++) {
                double d = y[e] - f[e];
                gap -= cost[e] * d;
                num += cost[e] * d;
                den += g.w[e] * d * d;
            }
            double cf = objective(f);
            r.lb = max(r.lb, cf - gap);
            r.iters = k + 1;
            if (gap <= 1e-9 * cf) break;
            double alpha = den > 0 ? min(1.0, max(0.0, -num / (2 * den))) : 0.0;
            for (int e = 0; e < E; e++) f[e] += alpha * (y[e] - f[e]);
        }
        r.ub = objective(f);
        return r;
    }
};

// =============================================================================
//  8. One seed = one graph + T time steps, all four methods
// =============================================================================
struct SeedResult {
    Metrics m[4];
    double lb = 0, fwub = 0, prepMs = 0;
    int bad = 0;
};

static SeedResult runSeed(const Config& cfg, double gamma, ll seed, bool verbose, FILE* dump) {
    SeedResult out;
    Gen gen(seed);
    Instance inst;
    inst.g = genGraph(gen, cfg.V, cfg.E);
    inst.init();
    const Graph& g = inst.g;
    mt19937_64 rr(12345);                   // stream of the random-path baseline
    Router rt(inst, cfg.fast, rr);

    if (dump) {
        fprintf(dump, "%d %d %d\n", g.V, g.E, cfg.T);
        for (int e = 0; e < g.E; e++) fprintf(dump, "%d %d %d\n", g.eu[e], g.ev[e], g.w[e]);
    }

    Metrics sum[4];
    for (int t = 0; t < cfg.T; t++) {
        vector<Request> reqs = genRequests(gen, g, cfg.R, cfg.Nmax, cfg.hot);
        ll nt = 0;
        for (auto& q : reqs) nt += q.n;
        ll pen = llround(1000.0 * gamma * (double)nt);
        if (dump) {
            fprintf(dump, "%d\n", (int)reqs.size());
            for (auto& q : reqs) fprintf(dump, "%d %d %d\n", q.n, q.s, q.d);
        }
        if (cfg.fast)       // preprocessing, timed separately (graph is fixed, caches persist)
            for (auto& q : reqs) { inst.wInfo(q.d); inst.hInfo(q.d); }

        for (int m = 0; m < 4; m++) {
            rt.reset(pen);
            auto t0 = chrono::steady_clock::now();
            auto asg = runMethod(rt, reqs, m, cfg);
            double ms = chrono::duration<double, milli>(chrono::steady_clock::now() - t0).count();
            Metrics x = measure(rt);
            x.ms = ms;
            if (cfg.check && !verify(g, reqs, asg, rt)) {
                ++out.bad;
                fprintf(stderr, "VERIFY FAILED: seed %lld step %d method %s\n", seed, t, NAMES[m]);
            }
            if (verbose && m == 2) {
                printf("--- Time step %d (Proposed) ---\n", t);
                report(g, reqs, asg, rt);
            }
            sum[m].add(x);
        }
        if (cfg.fw > 0) {
            FWSolver fw(g, reqs, gamma);
            FWResult r = fw.solve(cfg.fw);
            out.lb += r.lb;
            out.fwub += r.ub;
        }
    }
    for (int m = 0; m < 4; m++) { sum[m].scale(1.0 / cfg.T); out.m[m] = sum[m]; }
    out.lb /= cfg.T;
    out.fwub /= cfg.T;
    out.prepMs = inst.buildMs;
    return out;
}

// =============================================================================
//  9. Aggregation, printing, CSV
// =============================================================================
struct Summary { double mean = 0, sd = 0; };

static Summary summarize(const vector<double>& x) {
    Summary s;
    if (x.empty()) return s;
    for (double v : x) s.mean += v;
    s.mean /= x.size();
    if (x.size() > 1) {
        double q = 0;
        for (double v : x) q += (v - s.mean) * (v - s.mean);
        s.sd = sqrt(q / (x.size() - 1));
    }
    return s;
}

static Summary column(const vector<SeedResult>& res, int m, double Metrics::*f) {
    vector<double> x;
    for (auto& r : res) x.push_back(r.m[m].*f);
    return summarize(x);
}

static void printTable(const Config& cfg, double gamma, const vector<SeedResult>& res) {
    printf("\n=== gamma = %g | %d seed(s) x %d time step(s) | averages per time step ===\n", gamma,
           (int)res.size(), cfg.T);
    printf("%-15s %12s %8s %8s %10s %7s %6s %15s %9s %9s %11s\n", "Method", "Distance", "MaxLoad",
           "AvgLoad", "Variance", "p95", "Jain", "Cost", "vsSP(%)", "Time(ms)", "Pops");
    double spCost = column(res, 0, &Metrics::cost).mean;
    for (int m = 0; m < 4; m++) {
        double cost = column(res, m, &Metrics::cost).mean;
        printf("%-15s %12.1f %8.1f %8.2f %10.2f %7.1f %6.3f %15.1f %+9.1f %9.2f %11.0f\n", NAMES[m],
               column(res, m, &Metrics::dist).mean, column(res, m, &Metrics::mx).mean,
               column(res, m, &Metrics::avg).mean, column(res, m, &Metrics::var).mean,
               column(res, m, &Metrics::p95).mean, column(res, m, &Metrics::jain).mean, cost,
               (cost / spCost - 1.0) * 100.0, column(res, m, &Metrics::ms).mean,
               column(res, m, &Metrics::pops).mean);
    }
    if (res.size() > 1) {
        printf("\nStd-dev across seeds\n%-15s %12s %8s %15s %9s\n", "Method", "Distance", "MaxLoad",
               "Cost", "Time(ms)");
        for (int m = 0; m < 4; m++)
            printf("%-15s %12.1f %8.1f %15.1f %9.2f\n", NAMES[m],
                   column(res, m, &Metrics::dist).sd, column(res, m, &Metrics::mx).sd,
                   column(res, m, &Metrics::cost).sd, column(res, m, &Metrics::ms).sd);
        int wins = 0;
        for (auto& r : res) {
            int best = 0;
            for (int m = 1; m < 4; m++)
                if (r.m[m].cost < r.m[best].cost) best = m;
            if (best == 2) ++wins;
        }
        printf("Proposed has the lowest cost in %d of %d seeds.\n", wins, (int)res.size());
    }
    if (cfg.fw > 0) {
        vector<double> lb, gap, ub;
        for (auto& r : res) {
            lb.push_back(r.lb);
            ub.push_back(r.fwub);
            gap.push_back((r.m[2].cost - r.lb) / r.lb * 100.0);
        }
        Summary a = summarize(lb), b = summarize(ub), c = summarize(gap);
        printf("\nFrank-Wolfe (%d iterations): lower bound %.1f, relaxed optimum <= %.1f\n", cfg.fw,
               a.mean, b.mean);
        printf("Proposed is within %.1f%% (sd %.1f) of the lower bound.\n", c.mean, c.sd);
    }
    double skipped = column(res, 2, &Metrics::skipped).mean;
    double searches = column(res, 2, &Metrics::searches).mean;
    vector<double> prep;
    for (auto& r : res) prep.push_back(r.prepMs);
    printf("\nProposed: %.0f searches, %.0f rip-up evaluations skipped per step", searches, skipped);
    if (cfg.fast) printf(" | cache build %.1f ms per seed (shared by all steps)", summarize(prep).mean);
    printf("\n");
    int bad = 0;
    for (auto& r : res) bad += r.bad;
    if (cfg.check) printf("Verification: %s\n", bad ? "FAILED" : "all solutions valid");
}

static void writeCsv(FILE* f, double gamma, const vector<SeedResult>& res, ll seed0) {
    for (size_t i = 0; i < res.size(); i++)
        for (int m = 0; m < 4; m++) {
            const Metrics& x = res[i].m[m];
            fprintf(f, "%g,%lld,%s,%.1f,%.1f,%.2f,%.2f,%.1f,%.3f,%.1f,%.1f,%.3f\n", gamma,
                    seed0 + (ll)i, NAMES[m], x.dist, x.mx, x.avg, x.var, x.p95, x.jain, x.wl2, x.cost,
                    x.ms);
        }
}

// =============================================================================
//  10. main
// =============================================================================
int main(int argc, char** argv) {
    Config cfg;
    if (!parseArgs(argc, argv, cfg)) { usage(); return 1; }
    if (cfg.verbose) cfg.threads = 1;

    FILE* csv = nullptr;
    if (!cfg.csv.empty()) {
        csv = fopen(cfg.csv.c_str(), "w");
        if (!csv) { fprintf(stderr, "cannot open %s\n", cfg.csv.c_str()); return 1; }
        fprintf(csv, "gamma,seed,method,distance,maxload,avgload,variance,p95,jain,sum_wL2,cost,ms\n");
    }
    FILE* dump = cfg.dump.empty() ? nullptr : fopen(cfg.dump.c_str(), "w");

    printf("Graph: V=%d E=%d | T=%d R=%d Nmax=%d hot=%d%% K=%d P=%d seed=%lld seeds=%d fast=%d\n",
           cfg.V, max(cfg.E, cfg.V - 1), cfg.T, cfg.R, cfg.Nmax, cfg.hot, cfg.K, cfg.P, cfg.seed,
           cfg.seeds, (int)cfg.fast);

    for (double gamma : cfg.gammas) {
        vector<SeedResult> res(cfg.seeds);
        atomic<int> next{0};
        auto worker = [&]() {
            for (;;) {
                int i = next++;
                if (i >= cfg.seeds) break;
                res[i] = runSeed(cfg, gamma, cfg.seed + i, cfg.verbose, i == 0 ? dump : nullptr);
            }
        };
        int nth = min(cfg.threads, cfg.seeds);
        if (nth <= 1) worker();
        else {
            vector<thread> pool;
            for (int i = 0; i < nth; i++) pool.emplace_back(worker);
            for (auto& t : pool) t.join();
        }
        printTable(cfg, gamma, res);
        if (csv) writeCsv(csv, gamma, res, cfg.seed);
        dump = nullptr;     // only the first gamma run writes the instance dump
    }
    if (csv) fclose(csv);
    return 0;
}
