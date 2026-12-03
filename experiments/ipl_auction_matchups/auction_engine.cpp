// auction_engine.cpp
//
// IPL 2027 auction "war room" look-alike engine on real T20 ball-by-ball data
// (Cricsheet: IPL plus the other franchise leagues and T20Is), used to
// benchmark four GEMM optimisation levels.
//
// The scenario: during the auction (16 Dec 2026, Goa) an analyst changes the
// lens - "last three seasons only", "death overs", "weight recent form" - while
// a lot is being bid. Every lens change rebuilds the batter-vs-bowler matchup
// model and the all-pairs similarity between players, so the room can see
// "who plays like the player we just lost?" before the next bid.
//
// Pipeline per lens refresh:
//   1. aggregate   lens-weighted balls / runs / dismissals for every
//                  (phase, batter, bowler) cell
//   2. smooth      empirical-Bayes estimate of runs-per-ball and outs-per-ball
//                  for EVERY pair, shrinking sparse matchups towards
//                  (batter phase rate) x (bowler phase factor)
//   3. features    matchup fingerprint per player: deviation from the league
//                  against each opponent, per phase, for runs and outs;
//                  rows L2-normalised
//   4. GEMM        S = X * X^T  -> cosine similarity of every pair of players
//                  (done for batters and for bowlers)
//   5. top-k       best k look-alikes for every player among the candidates
//                  (active players or the official auction pool)
//
// Step 4 is >95% of the work and is timed at four CPU levels (L0-L3) and, when
// built with `make cuda`, a CUDA level L4 (see gemm_kernels.hpp, gemm_cuda.cu).

#include "gemm_kernels.hpp"

#include <array>
#include <chrono>
#include <cstdio>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <numeric>
#include <sstream>
#include <string>
#include <sys/stat.h>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#if defined(_WIN32)
#include <direct.h>
#endif

using gemm::Matrix;
using gemm::TileConfig;

namespace {

constexpr int kPhases = 3;
const char* const kPhaseNames[kPhases] = {"powerplay", "middle", "death"};

// Shrinkage strengths, in balls. A pair with n balls is trusted n / (n + k).
constexpr double kShrinkPlayer = 60.0;     // player phase rate towards league rate
constexpr double kShrinkPairRuns = 30.0;   // pair runs-per-ball towards prior
constexpr double kShrinkPairOuts = 120.0;  // pair outs-per-ball towards prior (rare events)
constexpr double kTolerance = 1e-4;

// ---------------------------------------------------------------------------
// Data loading
// ---------------------------------------------------------------------------

struct Player {
    std::string name;
    long balls = 0;
    int first_season = 0;
    int last_season = 0;
    std::string last_team;
    std::string leagues;  // e.g. "IPL;BBL;T20I", most balls first
    long ipl_balls = 0;
    std::string ipl_last_team;
};

struct Cell {
    int bat, bowl, season, phase, league;
    float balls, runs, outs;
};

struct Dataset {
    std::vector<Player> batters, bowlers;
    std::vector<Cell> cells;
    std::vector<std::string> league_names;  // index = league id
    int ipl_league = -1;
    int min_season = 9999;
    int max_season = 0;
};

std::vector<std::string> split_csv_line(const std::string& line) {
    std::vector<std::string> out;
    std::string cur;
    bool quoted = false;
    for (std::size_t i = 0; i < line.size(); ++i) {
        const char ch = line[i];
        if (quoted) {
            if (ch == '"' && i + 1 < line.size() && line[i + 1] == '"') { cur += '"'; ++i; }
            else if (ch == '"') quoted = false;
            else cur += ch;
        } else if (ch == '"') quoted = true;
        else if (ch == ',') { out.push_back(cur); cur.clear(); }
        else if (ch != '\r') cur += ch;
    }
    out.push_back(cur);
    return out;
}

// Reads a CSV with a header row; returns rows and a column-name -> index map.
struct Table {
    std::unordered_map<std::string, std::size_t> col;
    std::vector<std::vector<std::string>> rows;
    const std::string& get(const std::vector<std::string>& r, const std::string& name) const {
        static const std::string empty;
        const auto it = col.find(name);
        return (it == col.end() || it->second >= r.size()) ? empty : r[it->second];
    }
    bool has(const std::string& name) const { return col.count(name) > 0; }
};

Table read_csv(const std::string& path) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error("cannot open " + path + " - run `make data` (python3 prepare_data.py) first");
    Table t;
    std::string line;
    std::getline(in, line);
    const auto header = split_csv_line(line);
    for (std::size_t i = 0; i < header.size(); ++i) t.col[header[i]] = i;
    while (std::getline(in, line)) {
        if (!line.empty()) t.rows.push_back(split_csv_line(line));
    }
    return t;
}

std::vector<Player> load_players(const std::string& path) {
    const Table t = read_csv(path);
    std::vector<Player> players;
    for (const auto& r : t.rows) {
        if (std::stoul(t.get(r, "id")) != players.size()) throw std::runtime_error("ids must be dense in " + path);
        Player p;
        p.name = t.get(r, "name");
        p.balls = std::stol(t.get(r, "balls"));
        p.first_season = std::stoi(t.get(r, "first_season"));
        p.last_season = std::stoi(t.get(r, "last_season"));
        p.last_team = t.get(r, "last_team");
        p.leagues = t.has("leagues") ? t.get(r, "leagues") : "IPL";
        p.ipl_balls = t.has("ipl_balls") ? std::stol(t.get(r, "ipl_balls")) : p.balls;
        p.ipl_last_team = t.has("ipl_last_team") ? t.get(r, "ipl_last_team") : p.last_team;
        players.push_back(std::move(p));
    }
    return players;
}

std::string join_path(const std::string& dir, const std::string& name) {
    if (dir.empty() || dir == ".") return name;
    return (dir.back() == '/' || dir.back() == '\\') ? dir + name : dir + "/" + name;
}

bool file_exists(const std::string& path) {
    struct stat st {};
    return stat(path.c_str(), &st) == 0;
}

Dataset load_dataset(const std::string& dir) {
    Dataset d;
    d.batters = load_players(join_path(dir, "batters.csv"));
    d.bowlers = load_players(join_path(dir, "bowlers.csv"));
    if (file_exists(join_path(dir, "leagues.csv"))) {
        const Table lt = read_csv(join_path(dir, "leagues.csv"));
        for (const auto& r : lt.rows) {
            d.league_names.push_back(lt.get(r, "name"));
            if (lt.get(r, "code") == "ipl") d.ipl_league = static_cast<int>(d.league_names.size()) - 1;
        }
    } else {
        d.league_names = {"IPL"};
        d.ipl_league = 0;
    }
    if (d.league_names.size() > 32) throw std::runtime_error("at most 32 leagues are supported");
    const Table t = read_csv(join_path(dir, "matchups.csv"));
    const bool has_league = t.has("league");
    d.cells.reserve(t.rows.size());
    for (const auto& r : t.rows) {
        Cell c{std::stoi(t.get(r, "bat_id")), std::stoi(t.get(r, "bowl_id")), std::stoi(t.get(r, "season")),
               std::stoi(t.get(r, "phase")), has_league ? std::stoi(t.get(r, "league")) : 0,
               std::stof(t.get(r, "balls")), std::stof(t.get(r, "runs")), std::stof(t.get(r, "outs"))};
        if (c.bat < 0 || c.bat >= static_cast<int>(d.batters.size()) || c.bowl < 0 ||
            c.bowl >= static_cast<int>(d.bowlers.size()) || c.phase < 0 || c.phase >= kPhases || c.league < 0 ||
            c.league >= static_cast<int>(d.league_names.size())) {
            throw std::runtime_error("matchups.csv has an out-of-range id");
        }
        d.min_season = std::min(d.min_season, c.season);
        d.max_season = std::max(d.max_season, c.season);
        d.cells.push_back(c);
    }
    return d;
}

// ---------------------------------------------------------------------------
// Lens: which balls count, and how much
// ---------------------------------------------------------------------------

struct Lens {
    std::string name;
    int since = 0;              // first season included
    double half_life = 0.0;     // seasons; 0 = no recency decay
    std::array<double, kPhases> phase_w{1.0, 1.0, 1.0};
    std::uint32_t leagues = 0xffffffffu;  // bit per league id

    bool uses(int league) const { return (leagues >> league) & 1u; }

    std::string describe(const Dataset& d) const {
        std::ostringstream os;
        os << "seasons " << since << "-" << d.max_season;
        if (half_life > 0) os << ", half-life " << half_life << " seasons";
        os << ", phases ";
        bool first = true;
        for (int p = 0; p < kPhases; ++p) {
            if (phase_w[p] <= 0) continue;
            os << (first ? "" : "+") << kPhaseNames[p];
            first = false;
        }
        int n = 0;
        std::string list;
        for (std::size_t l = 0; l < d.league_names.size(); ++l) {
            if (uses(static_cast<int>(l))) { list += (n ? "+" : "") + d.league_names[l]; ++n; }
        }
        os << ", " << (n == static_cast<int>(d.league_names.size()) && n > 1 ? "all " + std::to_string(n) + " leagues"
                                                                             : list);
        return os.str();
    }
};

std::vector<Lens> preset_lenses(const Dataset& d) {
    const int last = d.max_season;
    if (d.league_names.size() <= 1) {  // IPL-only data
        return {
            {"all_time", d.min_season, 0.0, {1, 1, 1}},
            {"last3_seasons", last - 2, 0.0, {1, 1, 1}},
            {"recent_form", d.min_season, 2.0, {1, 1, 1}},
            {"powerplay_5y", last - 4, 0.0, {1, 0, 0}},
            {"middle_overs_5y", last - 4, 0.0, {0, 1, 0}},
            {"death_overs_5y", last - 4, 0.0, {0, 0, 1}},
        };
    }
    const std::uint32_t ipl = d.ipl_league >= 0 ? (1u << d.ipl_league) : 0xffffffffu;
    return {
        {"all_leagues_5y", last - 4, 0.0, {1, 1, 1}},
        {"all_leagues_all_time", d.min_season, 0.0, {1, 1, 1}},
        {"recent_form", d.min_season, 2.0, {1, 1, 1}},
        {"last3_seasons", last - 2, 0.0, {1, 1, 1}},
        {"ipl_only", d.min_season, 0.0, {1, 1, 1}, ipl},
        {"powerplay_5y", last - 4, 0.0, {1, 0, 0}},
        {"middle_overs_5y", last - 4, 0.0, {0, 1, 0}},
        {"death_overs_5y", last - 4, 0.0, {0, 0, 1}},
    };
}

// ---------------------------------------------------------------------------
// Stage 1 + 2: aggregate and smooth.
//
// Dense arrays cover only players with enough balls in the lens to appear as a
// profile row or as an opponent column; layout [(p * B + b) * W + w] over those
// compact indices. Player-level phase rates (the priors) use every ball.
// ---------------------------------------------------------------------------

struct MatchupModel {
    std::vector<int> bat_ids, bowl_ids;    // compact index -> player id
    std::vector<int> bat_pos, bowl_pos;    // player id -> compact index or -1
    int B = 0, W = 0;
    std::vector<float> N, R, O;            // lens-weighted balls, runs, outs (compact, dense)
    std::vector<double> bat_raw, bowl_raw; // unweighted lens balls per player id (eligibility)
    // Per phase and player id: weighted sums for the priors.
    std::array<std::vector<double>, kPhases> bn, br, bo, wn, wr, wo;
    // Priors: batter phase rates and bowler phase factors, per player id.
    std::array<std::vector<float>, kPhases> bat_r, bat_o, bowl_fr, bowl_fo;
    std::array<bool, kPhases> active{};
    std::size_t idx(int p, int b, int w) const {
        return (static_cast<std::size_t>(p) * B + b) * W + w;
    }
    // Smoothed runs-per-ball and outs-per-ball for compact indices (b, w).
    std::pair<float, float> est(int p, int b, int w) const {
        const std::size_t i = idx(p, b, w);
        const int bid = bat_ids[b], wid = bowl_ids[w];
        const double prior_r = static_cast<double>(bat_r[p][bid]) * bowl_fr[p][wid];
        const double prior_o = static_cast<double>(bat_o[p][bid]) * bowl_fo[p][wid];
        return {static_cast<float>((R[i] + kShrinkPairRuns * prior_r) / (N[i] + kShrinkPairRuns)),
                static_cast<float>((O[i] + kShrinkPairOuts * prior_o) / (N[i] + kShrinkPairOuts))};
    }
    double dense_mib() const { return 3.0 * kPhases * B * static_cast<double>(W) * sizeof(float) / 1048576.0; }
};

double lens_weight(const Dataset& d, const Lens& lens, const Cell& c) {
    if (c.season < lens.since || lens.phase_w[c.phase] <= 0 || !lens.uses(c.league)) return 0.0;
    double w = lens.phase_w[c.phase];
    if (lens.half_life > 0) w *= std::pow(0.5, (d.max_season - c.season) / lens.half_life);
    return w;
}

void aggregate(const Dataset& d, const Lens& lens, double min_rows, double min_cols, MatchupModel& m) {
    const int nb = static_cast<int>(d.batters.size()), nw = static_cast<int>(d.bowlers.size());
    m.bat_raw.assign(nb, 0.0);
    m.bowl_raw.assign(nw, 0.0);
    for (int p = 0; p < kPhases; ++p) {
        m.active[p] = lens.phase_w[p] > 0;
        m.bn[p].assign(nb, 0); m.br[p].assign(nb, 0); m.bo[p].assign(nb, 0);
        m.wn[p].assign(nw, 0); m.wr[p].assign(nw, 0); m.wo[p].assign(nw, 0);
    }
    // Pass 1: raw balls (eligibility) and weighted per-player sums (priors).
    for (const Cell& c : d.cells) {
        const double w = lens_weight(d, lens, c);
        if (w <= 0) continue;
        m.bat_raw[c.bat] += c.balls;
        m.bowl_raw[c.bowl] += c.balls;
        const int p = c.phase;
        m.bn[p][c.bat] += w * c.balls; m.br[p][c.bat] += w * c.runs; m.bo[p][c.bat] += w * c.outs;
        m.wn[p][c.bowl] += w * c.balls; m.wr[p][c.bowl] += w * c.runs; m.wo[p][c.bowl] += w * c.outs;
    }
    const double keep = std::min(min_rows, min_cols);
    m.bat_ids.clear();
    m.bowl_ids.clear();
    m.bat_pos.assign(nb, -1);
    m.bowl_pos.assign(nw, -1);
    for (int b = 0; b < nb; ++b)
        if (m.bat_raw[b] >= keep && m.bat_raw[b] > 0) { m.bat_pos[b] = static_cast<int>(m.bat_ids.size()); m.bat_ids.push_back(b); }
    for (int w = 0; w < nw; ++w)
        if (m.bowl_raw[w] >= keep && m.bowl_raw[w] > 0) { m.bowl_pos[w] = static_cast<int>(m.bowl_ids.size()); m.bowl_ids.push_back(w); }
    m.B = static_cast<int>(m.bat_ids.size());
    m.W = static_cast<int>(m.bowl_ids.size());
    const std::size_t n = static_cast<std::size_t>(kPhases) * m.B * m.W;
    m.N.assign(n, 0.f);
    m.R.assign(n, 0.f);
    m.O.assign(n, 0.f);
    // Pass 2: scatter into the dense compact arrays.
    for (const Cell& c : d.cells) {
        const int b = m.bat_pos[c.bat], w = m.bowl_pos[c.bowl];
        if (b < 0 || w < 0) continue;
        const double wt = lens_weight(d, lens, c);
        if (wt <= 0) continue;
        const std::size_t i = m.idx(c.phase, b, w);
        m.N[i] += static_cast<float>(wt * c.balls);
        m.R[i] += static_cast<float>(wt * c.runs);
        m.O[i] += static_cast<float>(wt * c.outs);
    }
}

void smooth(MatchupModel& m) {
    const std::size_t nb = m.bat_raw.size(), nw = m.bowl_raw.size();
    for (int p = 0; p < kPhases; ++p) {
        m.bat_r[p].assign(nb, 0.f); m.bat_o[p].assign(nb, 0.f);
        m.bowl_fr[p].assign(nw, 0.f); m.bowl_fo[p].assign(nw, 0.f);
        if (!m.active[p]) continue;
        double ln = 0, lr = 0, lo = 0;
        for (std::size_t b = 0; b < nb; ++b) { ln += m.bn[p][b]; lr += m.br[p][b]; lo += m.bo[p][b]; }
        if (ln <= 0) { m.active[p] = false; continue; }
        const double mu_r = lr / ln, mu_o = std::max(lo / ln, 1e-6);
        for (std::size_t b = 0; b < nb; ++b) {
            m.bat_r[p][b] = static_cast<float>((m.br[p][b] + kShrinkPlayer * mu_r) / (m.bn[p][b] + kShrinkPlayer));
            m.bat_o[p][b] = static_cast<float>((m.bo[p][b] + kShrinkPlayer * mu_o) / (m.bn[p][b] + kShrinkPlayer));
        }
        for (std::size_t w = 0; w < nw; ++w) {
            m.bowl_fr[p][w] = static_cast<float>((m.wr[p][w] + kShrinkPlayer * mu_r) / (m.wn[p][w] + kShrinkPlayer) / mu_r);
            m.bowl_fo[p][w] = static_cast<float>((m.wo[p][w] + kShrinkPlayer * mu_o) / (m.wn[p][w] + kShrinkPlayer) / mu_o);
        }
    }
}

// ---------------------------------------------------------------------------
// Stage 3: matchup fingerprints
// ---------------------------------------------------------------------------

enum class Role { Batter, Bowler };

struct Profiles {
    Role role;
    std::vector<int> rows;  // player ids (in their own list) that get a profile
    std::vector<int> cols;  // compact opponent indices that span the feature space
    Matrix X;               // rows x K, K = active phases * cols * 2
    Matrix Xt;              // K x rows (GEMM right-hand side), built by build_transpose
    std::size_t K = 0;
};

// Fills P in place. P is meant to live across lens refreshes: its matrices keep
// their buffers (Matrix::resize), so a refresh does not allocate, zero and
// page-fault ~30 MB per role again.
void build_profiles(const MatchupModel& m, Role role, double min_rows, double min_cols, Profiles& P) {
    P.role = role;
    P.rows.clear();
    P.cols.clear();
    const bool bat = role == Role::Batter;
    // Compact indices of profile rows and opponent columns.
    std::vector<int> row_c, col_c;
    const auto& own_ids = bat ? m.bat_ids : m.bowl_ids;
    const auto& opp_ids = bat ? m.bowl_ids : m.bat_ids;
    const auto& own_raw = bat ? m.bat_raw : m.bowl_raw;
    const auto& opp_raw = bat ? m.bowl_raw : m.bat_raw;
    for (std::size_t i = 0; i < own_ids.size(); ++i)
        if (own_raw[own_ids[i]] >= min_rows) { row_c.push_back(static_cast<int>(i)); P.rows.push_back(own_ids[i]); }
    for (std::size_t j = 0; j < opp_ids.size(); ++j)
        if (opp_raw[opp_ids[j]] >= min_cols) col_c.push_back(static_cast<int>(j));
    P.cols = col_c;
    std::vector<int> phases;
    for (int p = 0; p < kPhases; ++p)
        if (m.active[p]) phases.push_back(p);
    const std::size_t nr = row_c.size(), nc = col_c.size();
    P.K = phases.size() * nc * 2;
    if (nr == 0 || P.K == 0) throw std::runtime_error("lens leaves no players - lower --min-balls or widen the lens");

    P.X.resize(nr, P.K);
    const std::ptrdiff_t nr_s = static_cast<std::ptrdiff_t>(nr);
    // Fill smoothed estimates; feature k = ((phase slot * nc) + col) * 2 + {0 runs, 1 outs}.
    // The dense model is laid out [phase][batter][bowler].
    if (bat) {
        // Batter rows: the opponent (bowler) index is the fastest-varying one in the
        // model, so walking j reads N, R, O almost contiguously.
#pragma omp parallel for schedule(static)
        for (std::ptrdiff_t ii = 0; ii < nr_s; ++ii) {
            const std::size_t i = static_cast<std::size_t>(ii);
            float* x = P.X.row(i);
            for (std::size_t s = 0; s < phases.size(); ++s) {
                for (std::size_t j = 0; j < nc; ++j) {
                    const auto v = m.est(phases[s], row_c[i], col_c[j]);
                    x[(s * nc + j) * 2 + 0] = v.first;
                    x[(s * nc + j) * 2 + 1] = v.second;
                }
            }
        }
    } else {
        // Bowler rows: walking j (batters) for a fixed bowler would jump a whole
        // model row (W floats) per step in N, R and O. Instead each thread takes a
        // block of 32 bowler rows and, for every batter j, reads the 32 bowlers'
        // cells next to each other in the model, writing one column of the block.
        // Same values as the row-wise loop, only the visiting order changes.
        constexpr std::size_t RB = 32;
        const std::ptrdiff_t nblk = static_cast<std::ptrdiff_t>((nr + RB - 1) / RB);
#pragma omp parallel for schedule(static)
        for (std::ptrdiff_t bb = 0; bb < nblk; ++bb) {
            const std::size_t i0 = static_cast<std::size_t>(bb) * RB, i1 = std::min(nr, i0 + RB);
            for (std::size_t s = 0; s < phases.size(); ++s) {
                for (std::size_t j = 0; j < nc; ++j) {
                    const std::size_t k = (s * nc + j) * 2;
                    for (std::size_t i = i0; i < i1; ++i) {
                        const auto v = m.est(phases[s], col_c[j], row_c[i]);
                        float* x = P.X.row(i);
                        x[k + 0] = v.first;
                        x[k + 1] = v.second;
                    }
                }
            }
        }
    }
    // Centre every feature on the mean over profiled players (the league
    // baseline against that opponent in that phase). Column blocks of 256 per
    // thread keep the row walk stride-1.
    std::vector<double> mean(P.K, 0.0);
    const std::ptrdiff_t kblocks = static_cast<std::ptrdiff_t>((P.K + 255) / 256);
#pragma omp parallel for schedule(static)
    for (std::ptrdiff_t kb = 0; kb < kblocks; ++kb) {
        const std::size_t k0 = static_cast<std::size_t>(kb) * 256, k1 = std::min(P.K, k0 + 256);
        for (std::size_t i = 0; i < nr; ++i) {
            const float* x = P.X.row(i);
            for (std::size_t k = k0; k < k1; ++k) mean[k] += x[k];
        }
        for (std::size_t k = k0; k < k1; ++k) mean[k] /= static_cast<double>(nr);
    }
    double ss_runs = 0, ss_outs = 0;
#pragma omp parallel for schedule(static) reduction(+ : ss_runs, ss_outs)
    for (std::ptrdiff_t ii = 0; ii < nr_s; ++ii) {
        float* x = P.X.row(static_cast<std::size_t>(ii));
        for (std::size_t k = 0; k < P.K; k += 2) {
            x[k] = static_cast<float>(x[k] - mean[k]);
            x[k + 1] = static_cast<float>(x[k + 1] - mean[k + 1]);
            ss_runs += static_cast<double>(x[k]) * x[k];
            ss_outs += static_cast<double>(x[k + 1]) * x[k + 1];
        }
    }
    // Put runs and outs on a common scale, then L2-normalise each row so that
    // X * X^T is the cosine similarity.
    const double count = static_cast<double>(nr) * (P.K / 2);
    const float inv_sd[2] = {static_cast<float>(1.0 / std::sqrt(std::max(ss_runs / count, 1e-20))),
                             static_cast<float>(1.0 / std::sqrt(std::max(ss_outs / count, 1e-20)))};
#pragma omp parallel for schedule(static)
    for (std::ptrdiff_t ii = 0; ii < nr_s; ++ii) {
        float* x = P.X.row(static_cast<std::size_t>(ii));
        double norm = 0;
        for (std::size_t k = 0; k < P.K; ++k) {
            x[k] *= inv_sd[k & 1];
            norm += static_cast<double>(x[k]) * x[k];
        }
        const float inv = norm > 0 ? static_cast<float>(1.0 / std::sqrt(norm)) : 0.f;
        for (std::size_t k = 0; k < P.K; ++k) x[k] *= inv;
    }
}

// X^T for the kernels that take the right-hand side as a separate K x rows
// matrix (L0-L4). Timed as its own stage: L5 reads X for both operands and
// skips it.
void build_transpose(Profiles& P) {
    const std::size_t nr = P.X.rows();
    // Blocked transpose (32 x 32 tiles) so both sides stay cache-friendly.
    P.Xt.resize(P.K, nr);
    const std::ptrdiff_t tk = static_cast<std::ptrdiff_t>((P.K + 31) / 32);
#pragma omp parallel for schedule(static)
    for (std::ptrdiff_t kb = 0; kb < tk; ++kb) {
        const std::size_t k0 = static_cast<std::size_t>(kb) * 32, k1 = std::min(P.K, k0 + 32);
        for (std::size_t i0 = 0; i0 < nr; i0 += 32) {
            const std::size_t i1 = std::min(nr, i0 + 32);
            for (std::size_t k = k0; k < k1; ++k)
                for (std::size_t i = i0; i < i1; ++i) P.Xt.at(k, i) = P.X.at(i, k);
        }
    }
}

// ---------------------------------------------------------------------------
// Stage 5: top-k look-alikes among candidates
// ---------------------------------------------------------------------------

struct Neighbour {
    int row;
    float score;
};

std::vector<std::vector<Neighbour>> top_k(const Matrix& S, const std::vector<char>& is_candidate, int k) {
    const std::ptrdiff_t n = static_cast<std::ptrdiff_t>(S.rows());
    std::vector<std::vector<Neighbour>> out(static_cast<std::size_t>(n));
#pragma omp parallel for schedule(dynamic, 16)
    for (std::ptrdiff_t i = 0; i < n; ++i) {
        std::vector<Neighbour> best;
        best.reserve(static_cast<std::size_t>(k) + 1);
        const float* s = S.row(static_cast<std::size_t>(i));
        for (std::ptrdiff_t j = 0; j < n; ++j) {
            if (j == i || !is_candidate[static_cast<std::size_t>(j)]) continue;
            if (static_cast<int>(best.size()) < k || s[j] > best.back().score) {
                Neighbour nb{static_cast<int>(j), s[j]};
                auto pos = std::upper_bound(best.begin(), best.end(), nb,
                                            [](const Neighbour& a, const Neighbour& b) { return a.score > b.score; });
                best.insert(pos, nb);
                if (static_cast<int>(best.size()) > k) best.pop_back();
            }
        }
        out[static_cast<std::size_t>(i)] = std::move(best);
    }
    return out;
}
// ---------------------------------------------------------------------------
// Options and helpers
// ---------------------------------------------------------------------------

struct Options {
    std::string data_dir = "data";
    std::string out_dir = "results";
    std::string lens_name;  // empty = first preset
    int since = -1;
    double half_life = -1;
    std::array<double, kPhases> phase_w{-1, -1, -1};
    int active_since = -1;
    std::string pool_file;
    int topk = 5;
    double min_balls = 30;       // balls for a player to get a profile row
    double min_opp_balls = 30;   // balls for an opponent to become a feature column
    int repeats = 3;
    int naive_repeats = 1;
    int warmup = 1;
    int only_level = -1;
    int sweep_level = -1;        // -1 = fastest level built in (L4 with CUDA, else L3)
    bool verify = true;
    bool sweep = false;
    bool study = false;          // --study: machine peaks, thread scaling, tile sweep, roofline points
    bool tile_sweep = true;      // --no-tile-sweep skips the (slow) L2 part of --study
    std::vector<int> study_threads;  // --study-threads 1,2,4,...  (default: powers of two up to max, plus max)
    bool list_lenses = false;
    TileConfig tiles;
};

template <class F>
double time_ms(F&& f) {
    const auto t0 = std::chrono::steady_clock::now();
    f();
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    const std::size_t n = v.size();
    return n % 2 ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

void make_directory(const std::string& path) {
    if (path.empty() || file_exists(path)) return;
#if defined(_WIN32)
    _mkdir(path.c_str());
#else
    mkdir(path.c_str(), 0755);
#endif
    if (!file_exists(path)) throw std::runtime_error("cannot create " + path);
}

std::string fmt(double v, int precision) {
    if (std::isnan(v)) return "";
    std::ostringstream os;
    os << std::fixed << std::setprecision(precision) << v;
    return os.str();
}

std::string fmt_sci(double v) {
    if (std::isnan(v)) return "";
    std::ostringstream os;
    os << std::scientific << std::setprecision(3) << v;
    return os.str();
}

std::string csv_quote(const std::string& s) {
    if (s.find_first_of(",\"") == std::string::npos) return s;
    std::string out = "\"";
    for (char c : s) out += (c == '"') ? std::string("\"\"") : std::string(1, c);
    return out + "\"";
}

Lens resolve_lens(const Dataset& d, const Options& opt) {
    const auto presets = preset_lenses(d);
    Lens lens = presets.front();
    bool found = opt.lens_name.empty();
    for (const Lens& l : presets) {
        if (l.name == opt.lens_name) { lens = l; found = true; }
    }
    if (!found) {
        std::string names;
        for (const Lens& l : presets) names += " " + l.name;
        throw std::invalid_argument("unknown --lens " + opt.lens_name + " (choose from:" + names + ")");
    }
    const bool custom = opt.since >= 0 || opt.half_life >= 0 || opt.phase_w[0] >= 0;
    if (opt.since >= 0) lens.since = opt.since;
    if (opt.half_life >= 0) lens.half_life = opt.half_life;
    if (opt.phase_w[0] >= 0) lens.phase_w = opt.phase_w;
    if (custom) lens.name = "custom";
    return lens;
}

// Candidates for look-alikes: names from the auction pool file if given,
// otherwise players who appeared in or after `active_since`.
std::vector<char> candidate_mask(const Profiles& P, const std::vector<Player>& players, const Options& opt,
                                 int active_since, const std::unordered_set<std::string>& pool) {
    std::vector<char> mask(P.rows.size(), 0);
    for (std::size_t i = 0; i < P.rows.size(); ++i) {
        const Player& pl = players[P.rows[i]];
        mask[i] = opt.pool_file.empty() ? (pl.last_season >= active_since) : (pool.count(pl.name) > 0);
    }
    return mask;
}

std::unordered_set<std::string> load_pool(const std::string& path) {
    std::unordered_set<std::string> pool;
    if (path.empty()) return pool;
    std::ifstream in(path);
    if (!in) throw std::runtime_error("cannot open pool file " + path);
    std::string line;
    while (std::getline(in, line)) {
        while (!line.empty() && (line.back() == '\r' || line.back() == ' ')) line.pop_back();
        if (!line.empty() && line[0] != '#') pool.insert(line);
    }
    return pool;
}

void write_lookalikes(std::ofstream& out, const Lens& lens, const Profiles& P, const MatchupModel& m,
                      const std::vector<Player>& players, const std::vector<std::vector<Neighbour>>& nn) {
    const bool bat = P.role == Role::Batter;
    const auto& balls = bat ? m.bat_raw : m.bowl_raw;
    for (std::size_t i = 0; i < P.rows.size(); ++i) {
        const int a_id = P.rows[i];
        const Player& a = players[a_id];
        for (std::size_t r = 0; r < nn[i].size(); ++r) {
            const int b_id = P.rows[nn[i][r].row];
            const Player& b = players[b_id];
            out << lens.name << ',' << (bat ? "batter" : "bowler") << ',' << csv_quote(a.name) << ','
                << csv_quote(a.last_team) << ',' << a.last_season << ',' << csv_quote(a.leagues) << ','
                << fmt(balls[a_id], 1) << ',' << (r + 1) << ',' << csv_quote(b.name) << ',' << csv_quote(b.last_team)
                << ',' << b.last_season << ',' << csv_quote(b.leagues) << ',' << fmt(balls[b_id], 1) << ','
                << csv_quote(b.ipl_last_team) << ',' << fmt(nn[i][r].score, 4) << '\n';
        }
    }
}

const char* kLookalikeHeader =
    "lens,role,player,player_team,player_last_season,player_leagues,player_lens_balls,rank,match,match_team,"
    "match_last_season,match_leagues,match_lens_balls,match_ipl_team,cosine\n";

void write_f32(const std::string& path, const Matrix& M) {
    std::ofstream out(path, std::ios::binary);
    if (!out) throw std::runtime_error("cannot write " + path);
    for (std::size_t i = 0; i < M.rows(); ++i) {
        out.write(reinterpret_cast<const char*>(M.row(i)), static_cast<std::streamsize>(M.cols() * sizeof(float)));
    }
}

void write_matrix_dump(const std::string& dir, const Profiles& P, const MatchupModel& m, const Dataset& d,
                       const Matrix& S, const std::string& tag) {
    const bool bat = P.role == Role::Batter;
    const std::vector<Player>& players = bat ? d.batters : d.bowlers;
    const std::vector<Player>& opponents = bat ? d.bowlers : d.batters;
    const auto& opp_ids = bat ? m.bowl_ids : m.bat_ids;
    write_f32(join_path(dir, "X_" + tag + ".f32"), P.X);
    write_f32(join_path(dir, "S_" + tag + ".f32"), S);
    std::ofstream meta(join_path(dir, "matrices_" + tag + ".json"));
    meta << "{\n  \"rows\": " << P.rows.size() << ",\n  \"K\": " << P.K
         << ",\n  \"dtype\": \"float32\",\n  \"layout\": \"row-major, no padding\",\n  \"names\": [";
    for (std::size_t i = 0; i < P.rows.size(); ++i) {
        std::string n = players[P.rows[i]].name;
        std::string esc;
        for (char c : n) esc += (c == '"' || c == '\\') ? std::string("\\") + c : std::string(1, c);
        meta << (i ? ", " : "") << '"' << esc << '"';
    }
    // Column labels: "<opponent>|<phase>|<runs or outs>", in feature order.
    meta << "],\n  \"columns\": [";
    std::size_t k = 0;
    for (int p = 0; p < kPhases; ++p) {
        if (!m.active[p]) continue;
        for (int c : P.cols) {
            std::string n = opponents[opp_ids[c]].name, esc;
            for (char ch : n) esc += (ch == '"' || ch == '\\') ? std::string("\\") + ch : std::string(1, ch);
            for (const char* metric : {"runs", "outs"}) {
                meta << (k++ ? ", " : "") << '"' << esc << '|' << kPhaseNames[p] << '|' << metric << '"';
            }
        }
    }
    meta << "]\n}\n";
}

// Heat-map slice: most-used active batters x most-used active bowlers in the lens.
void write_matchup_slice(const std::string& path, const MatchupModel& m, const Dataset& d, int active_since,
                         std::size_t n) {
    auto pick = [&](const std::vector<int>& ids, const std::vector<double>& raw, const std::vector<Player>& pl) {
        std::vector<int> compact;
        for (std::size_t c = 0; c < ids.size(); ++c)
            if (pl[ids[c]].last_season >= active_since) compact.push_back(static_cast<int>(c));
        std::sort(compact.begin(), compact.end(), [&](int a, int b) { return raw[ids[a]] > raw[ids[b]]; });
        if (compact.size() > n) compact.resize(n);
        return compact;
    };
    const auto bats = pick(m.bat_ids, m.bat_raw, d.batters);
    const auto bowls = pick(m.bowl_ids, m.bowl_raw, d.bowlers);
    std::ofstream out(path);
    out << "batter,bowler,phase,balls,runs,outs,est_runs_per_over,est_outs_per_over\n";
    for (int p = 0; p < kPhases; ++p) {
        if (!m.active[p]) continue;
        for (int b : bats) {
            for (int w : bowls) {
                const std::size_t i = m.idx(p, b, w);
                const auto e = m.est(p, b, w);
                out << csv_quote(d.batters[m.bat_ids[b]].name) << ',' << csv_quote(d.bowlers[m.bowl_ids[w]].name)
                    << ',' << kPhaseNames[p] << ',' << fmt(m.N[i], 2) << ',' << fmt(m.R[i], 2) << ','
                    << fmt(m.O[i], 2) << ',' << fmt(6.0 * e.first, 4) << ',' << fmt(6.0 * e.second, 5) << '\n';
            }
        }
    }
}

struct StageTimes {
    double aggregate = 0, smooth = 0, features = 0, transpose = 0, topk = 0;
    // Stages every level pays; X^T (transpose) is added only for levels that need it.
    double shared() const { return aggregate + smooth + features; }
    double refresh(const gemm::KernelInfo& k, double gemm_ms) const {
        return shared() + (k.needs_xt ? transpose : 0.0) + gemm_ms + topk;
    }
};

struct LevelResult {
    const gemm::KernelInfo* kernel = nullptr;
    double gemm_bat_ms = 0, gemm_bowl_ms = 0;
    gemm::GpuTiming gpu;  // L4 only: medians, batters + bowlers
    double rel_err = std::numeric_limits<double>::quiet_NaN();
    std::string verified = "skipped";
    double gemm_ms() const { return gemm_bat_ms + gemm_bowl_ms; }
};

// Median wall time of one GEMM call. For the GPU level the call includes the
// host-to-device and device-to-host copies; `gpu` (if given) receives the median
// of each part, from CUDA events.
double time_gemm(const gemm::KernelInfo& k, const Matrix& A, const Matrix& B, Matrix& C, const Options& opt,
                 gemm::GpuTiming* gpu = nullptr) {
    const bool naive = k.level == 0;
    const int reps = naive ? opt.naive_repeats : opt.repeats;
    // The first CUDA call creates the context and allocates device buffers, so
    // the GPU level always gets at least one untimed warm-up.
    const int warm = naive ? 0 : std::max(opt.warmup, k.gpu ? 1 : 0);
    for (int w = 0; w < warm; ++w) k.fn(A, B, C, opt.tiles);
    std::vector<double> t, h2d, kern, d2h;
    for (int r = 0; r < reps; ++r) {
        t.push_back(time_ms([&] { k.fn(A, B, C, opt.tiles); }));
#ifdef GEMM_WITH_CUDA
        if (k.gpu) {
            const gemm::GpuTiming& g = gemm::gpu_last_timing();
            h2d.push_back(g.h2d_ms);
            kern.push_back(g.kernel_ms);
            d2h.push_back(g.d2h_ms);
        }
#endif
    }
    if (gpu != nullptr && k.gpu && !kern.empty()) {
        gpu->h2d_ms += median(h2d);
        gpu->kernel_ms += median(kern);
        gpu->d2h_ms += median(d2h);
    }
    return median(t);
}

std::string device_label(const gemm::KernelInfo& k) {
#ifdef GEMM_WITH_CUDA
    if (k.gpu) return gemm::gpu_device_name() + (gemm::use_pinned_host() ? ", pinned host" : "");
#endif
    return k.multithreaded ? "cpu x" + std::to_string(gemm::max_threads()) : "cpu x1";
}

const gemm::KernelInfo& kernel_for_level(int level) {
    const auto& ks = gemm::kernels();
    if (level < 0) return ks.back();
    for (const auto& k : ks)
        if (k.level == level) return k;
    throw std::invalid_argument("GEMM level " + std::to_string(level) + " is not built into this binary" +
                                (level >= 4 ? " (build with `make cuda`)" : ""));
}

// ---------------------------------------------------------------------------
// Mode 1: benchmark all GEMM levels on one lens
// ---------------------------------------------------------------------------

int run_benchmark(const Dataset& d, const Options& opt) {
    const Lens lens = resolve_lens(d, opt);
    const int active_since = opt.active_since >= 0 ? opt.active_since : d.max_season - 1;
    const auto pool = load_pool(opt.pool_file);
    std::cout << "Lens '" << lens.name << "': " << lens.describe(d) << "\n";
    std::cout << "Candidates: " << (opt.pool_file.empty() ? "players active since " + std::to_string(active_since)
                                                          : std::to_string(pool.size()) + " names from " + opt.pool_file)
              << "\n";

    // Shared stages (identical for every GEMM level), median over repeats.
    MatchupModel m;
    Profiles Pb, Pw;
    StageTimes st;
    {
        std::vector<double> ta, ts, tf, tt;
        for (int r = 0; r < std::max(1, opt.repeats); ++r) {
            ta.push_back(time_ms([&] { aggregate(d, lens, opt.min_balls, opt.min_opp_balls, m); }));
            ts.push_back(time_ms([&] { smooth(m); }));
            tf.push_back(time_ms([&] {
                build_profiles(m, Role::Batter, opt.min_balls, opt.min_opp_balls, Pb);
                build_profiles(m, Role::Bowler, opt.min_balls, opt.min_opp_balls, Pw);
            }));
            tt.push_back(time_ms([&] {
                build_transpose(Pb);
                build_transpose(Pw);
            }));
        }
        st.aggregate = median(ta);
        st.smooth = median(ts);
        st.features = median(tf);
        st.transpose = median(tt);
    }
    const double flop_bat = 2.0 * Pb.rows.size() * Pb.rows.size() * Pb.K;
    const double flop_bowl = 2.0 * Pw.rows.size() * Pw.rows.size() * Pw.K;
    std::cout << "Dense matchup model: " << m.B << " batters x " << m.W << " bowlers x " << kPhases << " phases ("
              << fmt(m.dense_mib(), 0) << " MiB)\n";
    std::cout << "Batters: X " << Pb.rows.size() << " x " << Pb.K << "  ->  S " << Pb.rows.size() << " x "
              << Pb.rows.size() << "\n";
    std::cout << "Bowlers: X " << Pw.rows.size() << " x " << Pw.K << "  ->  S " << Pw.rows.size() << " x "
              << Pw.rows.size() << "\n";
    std::cout << "GEMM work per refresh: " << fmt((flop_bat + flop_bowl) / 1e9, 2) << " GFLOP; shared stages "
              << fmt(st.shared(), 1) << " ms; OpenMP threads " << gemm::max_threads() << "\n";
#ifdef GEMM_WITH_CUDA
    std::cout << "GPU: " << gemm::gpu_device_name() << "\n";
#endif
    std::cout << "\n";

    Matrix ref_b(Pb.rows.size(), Pb.rows.size()), ref_w(Pw.rows.size(), Pw.rows.size());
    Matrix out_b(Pb.rows.size(), Pb.rows.size()), out_w(Pw.rows.size(), Pw.rows.size());
    Matrix best_b(Pb.rows.size(), Pb.rows.size()), best_w(Pw.rows.size(), Pw.rows.size());
    bool have_ref = false, all_ok = true;
    double best_ms = std::numeric_limits<double>::infinity();
    std::vector<LevelResult> results;

    for (const auto& k : gemm::kernels()) {
        if (opt.only_level >= 0 && k.level != opt.only_level) {
            if (k.level == 0 && opt.verify) {
                std::cout << "  computing untimed Level 0 reference...\n";
                gemm::gemm_l0_naive_ijk(Pb.X, Pb.Xt, ref_b, opt.tiles);
                gemm::gemm_l0_naive_ijk(Pw.X, Pw.Xt, ref_w, opt.tiles);
                have_ref = true;
            }
            continue;
        }
        std::cout << "  " << std::left << std::setw(20) << k.name << std::right << std::flush;
        LevelResult r;
        r.kernel = &k;
        Matrix& cb = k.level == 0 ? ref_b : out_b;
        Matrix& cw = k.level == 0 ? ref_w : out_w;
        r.gemm_bat_ms = time_gemm(k, Pb.X, Pb.Xt, cb, opt, &r.gpu);
        r.gemm_bowl_ms = time_gemm(k, Pw.X, Pw.Xt, cw, opt, &r.gpu);
        std::cout << "  GEMM " << std::setw(10) << fmt(r.gemm_ms(), 2) << " ms";
        if (k.gpu)
            std::cout << "  (H2D " << fmt(r.gpu.h2d_ms, 2) << " + kernel " << fmt(r.gpu.kernel_ms, 2) << " + D2H "
                      << fmt(r.gpu.d2h_ms, 2) << " ms)";
        std::cout << "\n";
        if (k.level == 0) {
            have_ref = true;
            r.rel_err = 0;
            r.verified = "reference";
        } else if (opt.verify && have_ref) {
            r.rel_err = std::max(gemm::compare(ref_b, out_b).rel(), gemm::compare(ref_w, out_w).rel());
            r.verified = r.rel_err <= kTolerance ? "pass" : "FAIL";
            if (r.verified == "FAIL") all_ok = false;
        }
        if (r.verified != "FAIL" && r.gemm_ms() < best_ms) {
            best_ms = r.gemm_ms();
            const Matrix& sb = k.level == 0 ? ref_b : out_b;
            const Matrix& sw = k.level == 0 ? ref_w : out_w;
            std::memcpy(best_b.data(), sb.data(), sb.rows() * sb.ld() * sizeof(float));
            std::memcpy(best_w.data(), sw.data(), sw.rows() * sw.ld() * sizeof(float));
        }
        results.push_back(r);
    }

    // Stage 5 on the best verified similarity matrices.
    std::vector<std::vector<Neighbour>> nn_b, nn_w;
    const auto cand_b = candidate_mask(Pb, d.batters, opt, active_since, pool);
    const auto cand_w = candidate_mask(Pw, d.bowlers, opt, active_since, pool);
    st.topk = time_ms([&] {
        nn_b = top_k(best_b, cand_b, opt.topk);
        nn_w = top_k(best_w, cand_w, opt.topk);
    });

    double naive_total = std::numeric_limits<double>::quiet_NaN(), naive_gemm = naive_total;
    for (const auto& r : results)
        if (r.kernel->level == 0) { naive_gemm = r.gemm_ms(); naive_total = st.refresh(*r.kernel, r.gemm_ms()); }

    std::cout << "\n=== Lens refresh: " << lens.name << " ===\n";
    std::cout << std::left << std::setw(20) << "kernel" << std::right << std::setw(8) << "threads" << std::setw(12)
              << "GEMM ms" << std::setw(12) << "refresh ms" << std::setw(10) << "GFLOPS" << std::setw(10) << "speedup"
              << std::setw(11) << "rel err" << std::setw(11) << "check" << "\n"
              << std::string(94, '-') << "\n";
    const std::string csv_path = join_path(opt.out_dir, "benchmark_auction.csv");
    std::ofstream csv(csv_path);
    csv << "lens,level,kernel,threads,bat_rows,bat_K,bowl_rows,bowl_K,gflop,aggregate_ms,smooth_ms,features_ms,"
           "transpose_ms,gemm_bat_ms,gemm_bowl_ms,gemm_ms,topk_ms,refresh_ms,gflops,speedup_gemm,speedup_refresh,max_rel_err,"
           "verified,device,gpu_h2d_ms,gpu_kernel_ms,gpu_d2h_ms,kernel_gflops\n";
    for (const auto& r : results) {
        const double total = st.refresh(*r.kernel, r.gemm_ms());
        const double gflops = (flop_bat + flop_bowl) / (r.gemm_ms() * 1e-3) / 1e9;
        const int threads = r.kernel->multithreaded ? gemm::max_threads() : 1;
        std::cout << std::left << std::setw(20) << r.kernel->name << std::right << std::setw(8)
                  << (r.kernel->gpu ? std::string("GPU") : std::to_string(threads))
                  << std::setw(12) << fmt(r.gemm_ms(), 2) << std::setw(12) << fmt(total, 2) << std::setw(10)
                  << fmt(gflops, 2) << std::setw(10)
                  << (std::isnan(naive_gemm) ? "n/a" : fmt(naive_gemm / r.gemm_ms(), 1) + "x") << std::setw(11)
                  << (std::isnan(r.rel_err) ? "n/a" : fmt_sci(r.rel_err)) << std::setw(11) << r.verified << "\n";
        csv << lens.name << ',' << r.kernel->level << ',' << r.kernel->name << ',' << threads << ','
            << Pb.rows.size() << ',' << Pb.K << ',' << Pw.rows.size() << ',' << Pw.K << ','
            << fmt((flop_bat + flop_bowl) / 1e9, 4) << ',' << fmt(st.aggregate, 3) << ',' << fmt(st.smooth, 3) << ','
            << fmt(st.features, 3) << ',' << fmt(r.kernel->needs_xt ? st.transpose : 0.0, 3) << ','
            << fmt(r.gemm_bat_ms, 3) << ',' << fmt(r.gemm_bowl_ms, 3) << ','
            << fmt(r.gemm_ms(), 3) << ',' << fmt(st.topk, 3) << ',' << fmt(total, 3) << ',' << fmt(gflops, 3) << ','
            << fmt(naive_gemm / r.gemm_ms(), 3) << ',' << fmt(naive_total / total, 3) << ',' << fmt_sci(r.rel_err)
            << ',' << r.verified << ',' << csv_quote(device_label(*r.kernel)) << ',';
        if (r.kernel->gpu)
            csv << fmt(r.gpu.h2d_ms, 3) << ',' << fmt(r.gpu.kernel_ms, 3) << ',' << fmt(r.gpu.d2h_ms, 3) << ','
                << fmt((flop_bat + flop_bowl) / (r.gpu.kernel_ms * 1e-3) / 1e9, 3) << '\n';
        else
            csv << ",,," << fmt(gflops, 3) << '\n';
    }
    std::cout << "\nShared stages: aggregate " << fmt(st.aggregate, 1) << " ms, smooth " << fmt(st.smooth, 1)
              << " ms, features " << fmt(st.features, 1) << " ms, X^T (L0-L4 only) " << fmt(st.transpose, 1)
              << " ms, top-k " << fmt(st.topk, 1) << " ms\n";
    std::cout << "CSV written: " << csv_path << "\n";

    std::ofstream la(join_path(opt.out_dir, "lookalikes.csv"));
    la << kLookalikeHeader;
    write_lookalikes(la, lens, Pb, m, d.batters, nn_b);
    write_lookalikes(la, lens, Pw, m, d.bowlers, nn_w);
    write_matrix_dump(opt.out_dir, Pb, m, d, best_b, "batters");
    write_matrix_dump(opt.out_dir, Pw, m, d, best_w, "bowlers");
    write_matchup_slice(join_path(opt.out_dir, "matchups_top.csv"), m, d, active_since, 20);
    std::cout << "Look-alikes, matrices and matchup slice written to " << opt.out_dir << "/\n";
    return all_ok ? 0 : 2;
}

// ---------------------------------------------------------------------------
// Mode 2: lens sweep - full refresh per preset lens with the fastest kernel
// ---------------------------------------------------------------------------

int run_sweep(const Dataset& d, const Options& opt) {
    const int active_since = opt.active_since >= 0 ? opt.active_since : d.max_season - 1;
    const auto pool = load_pool(opt.pool_file);
    const auto& l3 = kernel_for_level(opt.sweep_level);
    std::ofstream csv(join_path(opt.out_dir, "lens_sweep.csv"));
    csv << "lens,description,bat_rows,bat_K,bowl_rows,bowl_K,gflop,aggregate_ms,smooth_ms,features_ms,transpose_ms,"
           "gemm_ms,topk_ms,refresh_ms,threads,kernel,device\n";
    std::ofstream la(join_path(opt.out_dir, "lookalikes_by_lens.csv"));
    la << kLookalikeHeader;
    if (l3.gpu) {  // warm up the CUDA context outside the timed refreshes
        Matrix a(1, 1), b(1, 1), c(1, 1);
        l3.fn(a, b, c, opt.tiles);
    }
    std::cout << "Lens sweep with " << l3.name << " (" << device_label(l3) << "), median of "
              << opt.repeats << " refreshes each\n\n";
    std::cout << std::left << std::setw(18) << "lens" << std::right << std::setw(12) << "bat X" << std::setw(12)
              << "bowl X" << std::setw(9) << "GFLOP" << std::setw(12) << "GEMM ms" << std::setw(13) << "refresh ms"
              << "\n" << std::string(76, '-') << "\n";
    // Model, profiles and similarity matrices live across lenses, as they would
    // in the analyst's tool: switching lens reuses their buffers.
    MatchupModel m;
    Profiles Pb, Pw;
    Matrix Sb, Sw;
    for (const Lens& lens : preset_lenses(d)) {
        std::vector<double> ta, ts, tf, tt, tg, tk;
        std::vector<std::vector<Neighbour>> nn_b, nn_w;
        for (int r = 0; r < std::max(1, opt.repeats); ++r) {
            ta.push_back(time_ms([&] { aggregate(d, lens, opt.min_balls, opt.min_opp_balls, m); }));
            ts.push_back(time_ms([&] { smooth(m); }));
            tf.push_back(time_ms([&] {
                build_profiles(m, Role::Batter, opt.min_balls, opt.min_opp_balls, Pb);
                build_profiles(m, Role::Bowler, opt.min_balls, opt.min_opp_balls, Pw);
            }));
            tt.push_back(l3.needs_xt ? time_ms([&] {
                build_transpose(Pb);
                build_transpose(Pw);
            }) : 0.0);
            Sb.resize(Pb.rows.size(), Pb.rows.size());
            Sw.resize(Pw.rows.size(), Pw.rows.size());
            tg.push_back(time_ms([&] {
                l3.fn(Pb.X, Pb.Xt, Sb, opt.tiles);
                l3.fn(Pw.X, Pw.Xt, Sw, opt.tiles);
            }));
            const auto cb = candidate_mask(Pb, d.batters, opt, active_since, pool);
            const auto cw = candidate_mask(Pw, d.bowlers, opt, active_since, pool);
            tk.push_back(time_ms([&] {
                nn_b = top_k(Sb, cb, opt.topk);
                nn_w = top_k(Sw, cw, opt.topk);
            }));
        }
        const double gflop =
            2.0 * (static_cast<double>(Pb.rows.size()) * Pb.rows.size() * Pb.K +
                   static_cast<double>(Pw.rows.size()) * Pw.rows.size() * Pw.K) / 1e9;
        const double total = median(ta) + median(ts) + median(tf) + median(tt) + median(tg) + median(tk);
        std::cout << std::left << std::setw(18) << lens.name << std::right << std::setw(12)
                  << (std::to_string(Pb.rows.size()) + "x" + std::to_string(Pb.K)) << std::setw(12)
                  << (std::to_string(Pw.rows.size()) + "x" + std::to_string(Pw.K)) << std::setw(9) << fmt(gflop, 2)
                  << std::setw(12) << fmt(median(tg), 2) << std::setw(13) << fmt(total, 2) << "\n";
        csv << lens.name << ',' << csv_quote(lens.describe(d)) << ',' << Pb.rows.size() << ',' << Pb.K
            << ',' << Pw.rows.size() << ',' << Pw.K << ',' << fmt(gflop, 4) << ',' << fmt(median(ta), 3) << ','
            << fmt(median(ts), 3) << ',' << fmt(median(tf), 3) << ',' << fmt(median(tt), 3) << ','
            << fmt(median(tg), 3) << ','
            << fmt(median(tk), 3) << ',' << fmt(total, 3) << ',' << (l3.multithreaded ? gemm::max_threads() : 1)
            << ',' << l3.name << ',' << csv_quote(device_label(l3)) << '\n';
        write_lookalikes(la, lens, Pb, m, d.batters, nn_b);
        write_lookalikes(la, lens, Pw, m, d.bowlers, nn_w);
    }
    std::cout << "\nWritten: " << join_path(opt.out_dir, "lens_sweep.csv") << ", "
              << join_path(opt.out_dir, "lookalikes_by_lens.csv") << "\n";
    return 0;
}

void print_usage(const char* prog) {
    std::cout
        << "Usage: " << prog << " [options]\n"
        << "  --data DIR            prepared data (default data; run prepare_data.py first)\n"
        << "  --out DIR             output directory (default results)\n"
        << "  --lens NAME           a preset (default: the first one listed by --list-lenses)\n"
        << "  --list-lenses         print the preset lenses for the prepared data and exit\n"
        << "  --study               report study: machine peaks, L3 thread scaling, L2/L3 tile sweep, roofline points\n"
        << "  --study-threads LIST  thread counts for --study (default 1,2,4,... up to OMP_NUM_THREADS)\n"
        << "  --no-tile-sweep       --study without the slow L2 tile sweep\n"
        << "  --since YEAR          override: first season in the lens\n"
        << "  --half-life H         override: recency half-life in seasons (0 = none)\n"
        << "  --phases a,b,c        override: weights for powerplay, middle, death\n"
        << "  --sweep               time a full refresh for every preset lens with the fastest level\n"
        << "  --sweep-level L       level used by --sweep (default: 4 if built with CUDA, else 3)\n"
        << "  --pool FILE           auction pool, one Cricsheet-style name per line (e.g. 'V Kohli')\n"
        << "  --active-since YEAR   without --pool, candidates are players seen since YEAR (default last-1)\n"
        << "  --min-balls N         minimum lens balls to get a profile row (default 30)\n"
        << "  --min-opp-balls N     minimum lens balls for an opponent to be a feature column (default 30)\n"
        << "  --topk K              look-alikes per player (default 5)\n"
        << "  --repeats N           timed repetitions (default 3); --naive-repeats N for Level 0 (default 1)\n"
        << "  --warmup N            untimed warm-up runs for levels 1-5 (default 1; GPU levels always >= 1)\n"
        << "  --only L              run only GEMM level L (0-3, or 4-5 with CUDA), e.g. under perf stat\n"
        << "  --no-verify           skip the Level 0 comparison\n"
        << "  --pinned              CUDA builds: allocate host matrices in pinned (page-locked) memory\n"
        << "  --tile-i/--tile-k/--tile-j N   Level 2/3 tile sizes (default 32/32/256)\n"
        << "Level 3 threads follow OMP_NUM_THREADS. Levels 4-5 are present when built with `make cuda`"
        << (gemm::kHaveCuda ? " (this binary: yes).\n" : " (this binary: no).\n");
}

Options parse_args(int argc, char** argv) {
    Options o;
    auto need = [&](int& i) -> std::string {
        if (i + 1 >= argc) throw std::invalid_argument(std::string("missing value for ") + argv[i]);
        return argv[++i];
    };
    auto positive = [](const std::string& s, const char* what) {
        const long long v = std::stoll(s);
        if (v <= 0) throw std::invalid_argument(std::string(what) + " must be positive");
        return static_cast<std::size_t>(v);
    };
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--help" || a == "-h") { print_usage(argv[0]); std::exit(0); }
        else if (a == "--data") o.data_dir = need(i);
        else if (a == "--out") o.out_dir = need(i);
        else if (a == "--lens") o.lens_name = need(i);
        else if (a == "--since") o.since = std::stoi(need(i));
        else if (a == "--half-life") o.half_life = std::stod(need(i));
        else if (a == "--phases") {
            const auto parts = split_csv_line(need(i));
            if (parts.size() != 3) throw std::invalid_argument("--phases expects a,b,c");
            for (int p = 0; p < 3; ++p) o.phase_w[p] = std::stod(parts[p]);
            if (o.phase_w[0] <= 0 && o.phase_w[1] <= 0 && o.phase_w[2] <= 0)
                throw std::invalid_argument("--phases needs at least one positive weight");
        }
        else if (a == "--sweep") o.sweep = true;
        else if (a == "--study") o.study = true;
        else if (a == "--no-tile-sweep") o.tile_sweep = false;
        else if (a == "--study-threads") {
            for (const auto& part : split_csv_line(need(i))) o.study_threads.push_back(static_cast<int>(positive(part, "--study-threads")));
        }
        else if (a == "--pool") o.pool_file = need(i);
        else if (a == "--active-since") o.active_since = std::stoi(need(i));
        else if (a == "--min-balls") o.min_balls = std::stod(need(i));
        else if (a == "--min-opp-balls") o.min_opp_balls = std::stod(need(i));
        else if (a == "--list-lenses") o.list_lenses = true;
        else if (a == "--topk") o.topk = static_cast<int>(positive(need(i), "--topk"));
        else if (a == "--repeats") o.repeats = static_cast<int>(positive(need(i), "--repeats"));
        else if (a == "--naive-repeats") o.naive_repeats = static_cast<int>(positive(need(i), "--naive-repeats"));
        else if (a == "--warmup") o.warmup = std::stoi(need(i));
        else if (a == "--only") o.only_level = std::stoi(need(i));
        else if (a == "--sweep-level") o.sweep_level = std::stoi(need(i));
        else if (a == "--no-verify") o.verify = false;
        else if (a == "--pinned") {
            if (!gemm::kHaveCuda) throw std::invalid_argument("--pinned needs a CUDA build (make cuda)");
            gemm::use_pinned_host() = true;
        }
        else if (a == "--tile-i") o.tiles.bi = positive(need(i), "--tile-i");
        else if (a == "--tile-k") o.tiles.bk = positive(need(i), "--tile-k");
        else if (a == "--tile-j") o.tiles.bj = positive(need(i), "--tile-j");
        else throw std::invalid_argument("unknown option: " + a);
    }
    const int max_level = gemm::kernels().back().level;
    if (o.only_level < -1 || o.only_level > max_level)
        throw std::invalid_argument("--only must be 0.." + std::to_string(max_level) +
                                    (gemm::kHaveCuda ? "" : " (level 4 needs `make cuda`)"));
    if (o.sweep_level < -1 || o.sweep_level > max_level)
        throw std::invalid_argument("--sweep-level must be 0.." + std::to_string(max_level));
    if (o.warmup < 0) throw std::invalid_argument("--warmup must be >= 0");
    o.tiles.bj = gemm::round_up(o.tiles.bj, gemm::kAlignFloats);
    return o;
}

}  // namespace

// ---------------------------------------------------------------------------
// Mode 3: performance study for the report (CPU side; GPU points come from the
// benchmark CSV). Writes to --out:
//   machine_peaks.csv    STREAM-style triad bandwidth and an FMA-loop compute
//                        peak, 1 thread and all threads (the roofline's roofs)
//   thread_scaling.csv   full refresh with L3 at 1..N OpenMP threads
//   tile_sweep.csv       L2 (1 thread) and L3 (all threads) over tile shapes
//   roofline_points.csv  L3 on every preset lens: FLOPs, modelled bytes, GFLOPS
// ---------------------------------------------------------------------------

void set_threads(int t) {
#ifdef _OPENMP
    omp_set_num_threads(t);
#else
    (void)t;
#endif
}

// a[i] = b[i] + s * c[i] over arrays far larger than any cache; bytes counted as
// STREAM does (two reads + one write per element, no write-allocate).
double stream_triad_gbs(int threads) {
    set_threads(threads);
    const std::size_t n = std::size_t{1} << 25;  // 32 Mi floats = 128 MiB per array
    std::vector<float> a(n), b(n), c(n);
    const std::ptrdiff_t ns = static_cast<std::ptrdiff_t>(n);
#pragma omp parallel for schedule(static)
    for (std::ptrdiff_t i = 0; i < ns; ++i) { a[i] = 0.f; b[i] = 1.f; c[i] = 2.f; }  // first touch per thread
    double best = 1e30;
    for (int r = 0; r < 6; ++r) {
        const float s = 0.5f + 0.01f * r;
        best = std::min(best, time_ms([&] {
#pragma omp parallel for simd schedule(static)
            for (std::ptrdiff_t i = 0; i < ns; ++i) a[i] = b[i] + s * c[i];
        }));
    }
    volatile float sink = a[n / 2];
    (void)sink;
    return 3.0 * sizeof(float) * n / (best * 1e-3) / 1e9;
}

// Independent FMA chains held in registers: an empirical single-precision peak
// for this compiler and -march, the compute roof of the CPU roofline.
double fma_peak_gflops(int threads) {
    set_threads(threads);
    constexpr int V = 128;
    const long iters = 4'000'000;
    double best = 1e30;
    float total = 0.f;
    for (int r = 0; r < 3; ++r) {
        float sum = 0.f;
        best = std::min(best, time_ms([&] {
#pragma omp parallel reduction(+ : sum)
            {
                alignas(64) float acc[V];
                for (int j = 0; j < V; ++j) acc[j] = 1.0f + 1e-3f * j;
                const float x = 0.9999999f, y = 1e-7f;
                for (long it = 0; it < iters; ++it) {
#pragma omp simd aligned(acc : 64)
                    for (int j = 0; j < V; ++j) acc[j] = acc[j] * x + y;
                }
                for (int j = 0; j < V; ++j) sum += acc[j];
            }
        }));
        total += sum;
    }
    volatile float sink = total;
    (void)sink;
    return 2.0 * V * static_cast<double>(iters) * threads / (best * 1e-3) / 1e9;
}

int run_study(const Dataset& d, const Options& opt) {
    const int max_t = gemm::max_threads();
    const int active_since = opt.active_since >= 0 ? opt.active_since : d.max_season - 1;
    const auto pool = load_pool(opt.pool_file);
    const auto& l2 = kernel_for_level(2);
    const auto& l3 = kernel_for_level(3);
    const int reps = std::max(1, opt.repeats);

    // 1. Roofs
    std::cout << "Machine peaks (" << max_t << " OpenMP threads available)\n";
    std::ofstream pk(join_path(opt.out_dir, "machine_peaks.csv"));
    pk << "metric,threads,value,unit\n";
    for (int t : {1, max_t}) {
        const double bw = stream_triad_gbs(t), fl = fma_peak_gflops(t);
        pk << "stream_triad," << t << ',' << fmt(bw, 2) << ",GB/s\n" << "fma_peak," << t << ',' << fmt(fl, 2) << ",GFLOPS\n";
        std::cout << "  " << std::setw(2) << t << " thread(s): triad " << fmt(bw, 1) << " GB/s, FMA peak "
                  << fmt(fl, 1) << " GFLOPS\n";
        if (max_t == 1) break;
    }

    // 2. Thread scaling of the whole refresh on one lens
    const Lens lens = resolve_lens(d, opt);
    std::vector<int> threads = opt.study_threads;
    if (threads.empty()) {
        for (int t = 1; t < max_t; t *= 2) threads.push_back(t);
        threads.push_back(max_t);
    }
    MatchupModel m;
    Profiles Pb, Pw;
    Matrix Sb, Sw;
    std::vector<std::vector<Neighbour>> nn_b, nn_w;
    std::cout << "\nThread scaling, lens '" << lens.name << "', L3 tiles " << opt.tiles.bi << "/" << opt.tiles.bk
              << "/" << opt.tiles.bj << ", median of " << reps << "\n";
    std::ofstream ts(join_path(opt.out_dir, "thread_scaling.csv"));
    ts << "lens,threads,aggregate_ms,smooth_ms,features_ms,transpose_ms,gemm_ms,topk_ms,refresh_ms,gemm_gflops\n";
    double gflop = 0;
    for (int t : threads) {
        set_threads(t);
        std::vector<double> ta, tsm, tf, tt, tg, tk;
        for (int r = 0; r < reps + 1; ++r) {  // first round warms buffers and is dropped
            const double a = time_ms([&] { aggregate(d, lens, opt.min_balls, opt.min_opp_balls, m); });
            const double s = time_ms([&] { smooth(m); });
            const double f = time_ms([&] {
                build_profiles(m, Role::Batter, opt.min_balls, opt.min_opp_balls, Pb);
                build_profiles(m, Role::Bowler, opt.min_balls, opt.min_opp_balls, Pw);
            });
            const double x = time_ms([&] { build_transpose(Pb); build_transpose(Pw); });
            Sb.resize(Pb.rows.size(), Pb.rows.size());
            Sw.resize(Pw.rows.size(), Pw.rows.size());
            const double g = time_ms([&] { l3.fn(Pb.X, Pb.Xt, Sb, opt.tiles); l3.fn(Pw.X, Pw.Xt, Sw, opt.tiles); });
            const auto cb = candidate_mask(Pb, d.batters, opt, active_since, pool);
            const auto cw = candidate_mask(Pw, d.bowlers, opt, active_since, pool);
            const double k = time_ms([&] { nn_b = top_k(Sb, cb, opt.topk); nn_w = top_k(Sw, cw, opt.topk); });
            if (r == 0) continue;
            ta.push_back(a); tsm.push_back(s); tf.push_back(f); tt.push_back(x); tg.push_back(g); tk.push_back(k);
        }
        gflop = 2.0 * (static_cast<double>(Pb.rows.size()) * Pb.rows.size() * Pb.K +
                       static_cast<double>(Pw.rows.size()) * Pw.rows.size() * Pw.K) / 1e9;
        const double total = median(ta) + median(tsm) + median(tf) + median(tt) + median(tg) + median(tk);
        ts << lens.name << ',' << t << ',' << fmt(median(ta), 3) << ',' << fmt(median(tsm), 3) << ','
           << fmt(median(tf), 3) << ',' << fmt(median(tt), 3) << ',' << fmt(median(tg), 3) << ','
           << fmt(median(tk), 3) << ',' << fmt(total, 3) << ',' << fmt(gflop / (median(tg) * 1e-3), 2) << '\n';
        std::cout << "  " << std::setw(3) << t << " threads: GEMM " << std::setw(9) << fmt(median(tg), 1)
                  << " ms, features " << std::setw(7) << fmt(median(tf), 1) << " ms, refresh " << std::setw(9)
                  << fmt(total, 1) << " ms\n";
    }
    set_threads(max_t);

    // 3. Tile sweep on the same lens (profiles from the last scaling round)
    std::ofstream tl(join_path(opt.out_dir, "tile_sweep.csv"));
    tl << "lens,level,kernel,threads,bi,bk,bj,gemm_ms,gflops\n";
    const std::size_t BI[] = {16, 32, 64}, BK[] = {32, 64, 128, 256}, BJ[] = {256, 512, 1024, 2048};
    for (const gemm::KernelInfo* k : {&l3, &l2}) {
        if (k->level == 2 && !opt.tile_sweep) continue;
        const int t = k->multithreaded ? max_t : 1;
        const int kr = k->level == 2 ? 1 : reps;
        std::cout << "\nTile sweep " << k->name << " (" << t << " thread" << (t > 1 ? "s" : "") << ", "
                  << (sizeof(BI) / sizeof(BI[0])) * 4 * 4 << " shapes, median of " << kr << ")\n";
        double best = 1e30;
        gemm::TileConfig best_t;
        for (std::size_t bi : BI)
            for (std::size_t bk : BK)
                for (std::size_t bj : BJ) {
                    const gemm::TileConfig tc{bi, bk, bj};
                    std::vector<double> tg;
                    for (int r = 0; r < kr; ++r)
                        tg.push_back(time_ms([&] { k->fn(Pb.X, Pb.Xt, Sb, tc); k->fn(Pw.X, Pw.Xt, Sw, tc); }));
                    const double ms = median(tg);
                    tl << lens.name << ',' << k->level << ',' << k->name << ',' << t << ',' << bi << ',' << bk << ','
                       << bj << ',' << fmt(ms, 3) << ',' << fmt(gflop / (ms * 1e-3), 2) << '\n';
                    if (ms < best) { best = ms; best_t = tc; }
                }
        std::cout << "  best " << best_t.bi << "/" << best_t.bk << "/" << best_t.bj << ": " << fmt(best, 1) << " ms ("
                  << fmt(gflop / (best * 1e-3), 1) << " GFLOPS)\n";
    }

    // 4. Roofline points: L3 on every preset lens. Bytes are modelled two ways:
    //    compulsory (read X and X^T once, write S once) and the BI x BK x BJ
    //    blocking model (X re-read once per column tile, X^T once per row tile).
    std::ofstream rp(join_path(opt.out_dir, "roofline_points.csv"));
    rp << "lens,kernel,threads,gflop,bytes_compulsory,bytes_tile_model,gemm_ms,gflops\n";
    std::cout << "\nRoofline points, " << l3.name << " on every lens\n";
    for (const Lens& L : preset_lenses(d)) {
        aggregate(d, L, opt.min_balls, opt.min_opp_balls, m);
        smooth(m);
        build_profiles(m, Role::Batter, opt.min_balls, opt.min_opp_balls, Pb);
        build_profiles(m, Role::Bowler, opt.min_balls, opt.min_opp_balls, Pw);
        build_transpose(Pb);
        build_transpose(Pw);
        Sb.resize(Pb.rows.size(), Pb.rows.size());
        Sw.resize(Pw.rows.size(), Pw.rows.size());
        double fl = 0, bc = 0, bt = 0;
        for (const Profiles* P : {&Pb, &Pw}) {
            const double n = static_cast<double>(P->rows.size()), K = static_cast<double>(P->K);
            fl += 2.0 * n * n * K;
            bc += 4.0 * (2.0 * n * K + n * n);
            bt += 4.0 * (n * K * std::ceil(n / opt.tiles.bj) + K * n * std::ceil(n / opt.tiles.bi) + n * n);
        }
        l3.fn(Pb.X, Pb.Xt, Sb, opt.tiles);  // warm-up
        std::vector<double> tg;
        for (int r = 0; r < reps; ++r)
            tg.push_back(time_ms([&] { l3.fn(Pb.X, Pb.Xt, Sb, opt.tiles); l3.fn(Pw.X, Pw.Xt, Sw, opt.tiles); }));
        const double ms = median(tg);
        rp << L.name << ',' << l3.name << ',' << max_t << ',' << fmt(fl / 1e9, 4) << ',' << fmt(bc, 0) << ','
           << fmt(bt, 0) << ',' << fmt(ms, 3) << ',' << fmt(fl / 1e9 / (ms * 1e-3), 2) << '\n';
        std::cout << "  " << std::left << std::setw(22) << L.name << std::right << std::setw(9) << fmt(fl / 1e9, 2)
                  << " GFLOP  " << std::setw(9) << fmt(ms, 1) << " ms  " << fmt(fl / 1e9 / (ms * 1e-3), 1) << " GFLOPS\n";
    }
    std::cout << "\nWritten to " << opt.out_dir << "/: machine_peaks.csv, thread_scaling.csv, tile_sweep.csv, "
                 "roofline_points.csv\n";
    return 0;
}

int main(int argc, char** argv) {
    try {
        const Options opt = parse_args(argc, argv);
        make_directory(opt.out_dir);
        const Dataset d = load_dataset(opt.data_dir);
        std::cout << "T20 ball-by-ball " << d.min_season << "-" << d.max_season << " (" << d.league_names.size()
                  << (d.league_names.size() == 1 ? " league" : " leagues") << "): " << d.batters.size() << " batters, "
                  << d.bowlers.size() << " bowlers, " << d.cells.size() << " matchup cells\n";
        if (opt.list_lenses) {
            for (const Lens& l : preset_lenses(d)) std::cout << std::left << std::setw(22) << l.name << l.describe(d) << "\n";
            return 0;
        }
        if (opt.study) return run_study(d, opt);
        return opt.sweep ? run_sweep(d, opt) : run_benchmark(d, opt);
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << "\n";
        return 1;
    }
}
