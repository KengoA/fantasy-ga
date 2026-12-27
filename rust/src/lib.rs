use std::collections::HashMap;

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use rayon::prelude::*;

const PAR_THRESHOLD: usize = 4096;

#[pyclass]
struct RustBackend {
    rng: fastrand::Rng,
    salary_cap: f64,
    n_pos: usize,
    ids: Vec<i64>,
    salaries: Vec<f64>,
    fpts: Vec<f64>,
    pos_masks: Vec<u64>,
    pos_candidates: Vec<Vec<usize>>,
    id_to_row: HashMap<i64, usize>,
    team_ids: Vec<u32>,
    max_per_team: Option<usize>,
    min_teams: Option<usize>,
}

fn fill_unique_row(
    rng: &mut fastrand::Rng,
    pos_candidates: &[Vec<usize>],
    slot: &mut [usize],
) -> bool {
    let mut avail = Vec::new();
    for _ in 0..256 {
        let mut ok = true;
        for (j, cands) in pos_candidates.iter().enumerate() {
            let mut picked = cands[rng.usize(..cands.len())];
            if slot[..j].contains(&picked) {
                avail.clear();
                for &v in cands {
                    if !slot[..j].contains(&v) {
                        avail.push(v);
                    }
                }
                if avail.is_empty() {
                    ok = false;
                    break;
                }
                picked = avail[rng.usize(..avail.len())];
            }
            slot[j] = picked;
        }
        if ok {
            return true;
        }
    }
    false
}

impl RustBackend {
    fn extract_2d_f64(obj: &Bound<'_, PyAny>) -> PyResult<Vec<Vec<f64>>> {
        if let Ok(tolist) = obj.getattr("tolist") {
            let list_obj = tolist.call0()?;
            return list_obj.extract::<Vec<Vec<f64>>>();
        }
        obj.extract::<Vec<Vec<f64>>>()
    }

    fn extract_2d_i64(obj: &Bound<'_, PyAny>) -> PyResult<Vec<Vec<i64>>> {
        if let Ok(tolist) = obj.getattr("tolist") {
            let list_obj = tolist.call0()?;
            if let Ok(ints) = list_obj.extract::<Vec<Vec<i64>>>() {
                return Ok(ints);
            }
            let floats = list_obj.extract::<Vec<Vec<f64>>>()?;
            return Ok(floats
                .into_iter()
                .map(|r| r.into_iter().map(|v| v as i64).collect())
                .collect());
        }
        obj.extract::<Vec<Vec<i64>>>()
    }

    fn extract_1d_f64(obj: &Bound<'_, PyAny>) -> PyResult<Vec<f64>> {
        if let Ok(tolist) = obj.getattr("tolist") {
            return tolist.call0()?.extract::<Vec<f64>>();
        }
        obj.extract::<Vec<f64>>()
    }

    fn ensure_slots_nonempty(&self) -> PyResult<()> {
        for (j, cands) in self.pos_candidates.iter().enumerate() {
            if cands.is_empty() {
                return Err(PyValueError::new_err(format!(
                    "Position slot {j} has no eligible players"
                )));
            }
        }
        Ok(())
    }

    fn rows_to_ids(&self, rows: &[usize]) -> Vec<Vec<i64>> {
        if self.n_pos == 0 {
            return vec![];
        }
        rows.chunks_exact(self.n_pos)
            .map(|chunk| chunk.iter().map(|&r| self.ids[r]).collect())
            .collect()
    }

    fn ids_to_rows(&self, lineups: &[Vec<i64>]) -> PyResult<Vec<usize>> {
        let mut rows = Vec::with_capacity(lineups.len() * self.n_pos);
        for (idx, lineup) in lineups.iter().enumerate() {
            if lineup.len() != self.n_pos {
                return Err(PyValueError::new_err(format!(
                    "Lineup {idx} has length {}, expected {}",
                    lineup.len(),
                    self.n_pos
                )));
            }
            for &id in lineup {
                let &row = self
                    .id_to_row
                    .get(&id)
                    .ok_or_else(|| PyValueError::new_err(format!("Unknown player ID: {id}")))?;
                rows.push(row);
            }
        }
        Ok(rows)
    }

    fn create_random_rows(&mut self, n_pop: usize) -> PyResult<Vec<usize>> {
        if self.n_pos == 0 || n_pop == 0 {
            return Ok(vec![]);
        }
        self.ensure_slots_nonempty()?;
        let n_pos = self.n_pos;
        let mut rows = vec![0usize; n_pop * n_pos];
        let ok = if n_pop >= PAR_THRESHOLD {
            let pos_candidates = &self.pos_candidates;
            rows.par_chunks_exact_mut(n_pos)
                .map_init(fastrand::Rng::new, |rng, slot| {
                    fill_unique_row(rng, pos_candidates, slot)
                })
                .all(|x| x)
        } else {
            let pos_candidates = &self.pos_candidates;
            let rng = &mut self.rng;
            rows.chunks_exact_mut(n_pos)
                .all(|slot| fill_unique_row(rng, pos_candidates, slot))
        };
        if !ok {
            return Err(PyValueError::new_err(
                "Cannot satisfy unique player constraint for the given player pool",
            ));
        }
        Ok(rows)
    }

    fn check_teams(&self, chunk: &[usize]) -> bool {
        if self.team_ids.is_empty() || (self.max_per_team.is_none() && self.min_teams.is_none()) {
            return true;
        }
        let p = chunk.len();
        let mut tbuf = [0u32; 64];
        for (j, &r) in chunk.iter().enumerate() {
            tbuf[j] = self.team_ids[r];
        }
        let ts = &mut tbuf[..p];
        ts.sort_unstable();
        if self
            .min_teams
            .is_some_and(|min_t| 1 + ts.windows(2).filter(|w| w[0] != w[1]).count() < min_t)
        {
            return false;
        }
        if self
            .max_per_team
            .is_some_and(|k| k < p && (0..p - k).any(|j| ts[j] == ts[j + k]))
        {
            return false;
        }
        true
    }

    fn calc_scores_rows(&self, rows: &[usize]) -> Vec<f64> {
        if self.n_pos == 0 || rows.is_empty() {
            return vec![];
        }
        let n = rows.len() / self.n_pos;
        if n >= PAR_THRESHOLD {
            return rows
                .par_chunks_exact(self.n_pos)
                .map(|chunk| {
                    let mut sal = 0.0;
                    let mut fpt = 0.0;
                    for (i, &r) in chunk.iter().enumerate() {
                        if chunk[..i].contains(&r) {
                            return -1.0;
                        }
                        sal += self.salaries[r];
                        fpt += self.fpts[r];
                    }
                    if sal <= self.salary_cap && self.check_teams(chunk) {
                        fpt
                    } else {
                        -1.0
                    }
                })
                .collect();
        }

        let mut scores = Vec::with_capacity(n);
        for chunk in rows.chunks_exact(self.n_pos) {
            let mut sal = 0.0;
            let mut fpt = 0.0;
            let mut unique = true;
            for (i, &r) in chunk.iter().enumerate() {
                if chunk[..i].contains(&r) {
                    unique = false;
                    break;
                }
                sal += self.salaries[r];
                fpt += self.fpts[r];
            }
            if unique && sal <= self.salary_cap && self.check_teams(chunk) {
                scores.push(fpt);
            } else {
                scores.push(-1.0);
            }
        }
        scores
    }

    fn breed_rows(&mut self, rows: &[usize], scores: &[f64], n_breed: usize) -> Vec<usize> {
        let n = scores.len();
        if n == 0 || self.n_pos == 0 {
            return vec![];
        }
        let n_elites = n.min((n_breed / 4).max(2));
        let mut order: Vec<usize> = (0..n).collect();
        order.select_nth_unstable_by(n_elites - 1, |&a, &b| {
            scores[b]
                .partial_cmp(&scores[a])
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        let elite_indices = &order[..n_elites];

        let mut out = Vec::with_capacity((n_elites + n_breed) * self.n_pos);
        for &idx in elite_indices {
            out.extend_from_slice(&rows[idx * self.n_pos..(idx + 1) * self.n_pos]);
        }
        for _ in 0..n_breed {
            let i1 = elite_indices[self.rng.usize(..n_elites)];
            let i2 = elite_indices[self.rng.usize(..n_elites)];
            let p1 = &rows[i1 * self.n_pos..(i1 + 1) * self.n_pos];
            let p2 = &rows[i2 * self.n_pos..(i2 + 1) * self.n_pos];
            for j in 0..self.n_pos {
                let val = if self.rng.bool() { p1[j] } else { p2[j] };
                out.push(val);
            }
        }
        out
    }

    fn mutate_rows(&mut self, rows: &mut Vec<usize>, n_mutate: usize) -> PyResult<()> {
        if n_mutate == 0 || self.n_pos == 0 || rows.is_empty() {
            return Ok(());
        }
        self.ensure_slots_nonempty()?;
        let n_lineups = rows.len() / self.n_pos;
        if n_lineups == 0 {
            return Ok(());
        }
        let mut buf = vec![0usize; self.n_pos];
        for i in 0..n_mutate {
            let src_idx = self.rng.usize(..n_lineups);
            let start = src_idx * self.n_pos;
            buf.copy_from_slice(&rows[start..start + self.n_pos]);

            let n_swaps = if i % 2 == 1 && self.n_pos >= 2 { 2 } else { 1 };
            for _ in 0..n_swaps {
                let swap_pos = self.rng.usize(..self.n_pos);
                let cands = &self.pos_candidates[swap_pos];
                buf[swap_pos] = cands[self.rng.usize(..cands.len())];
            }
            rows.extend_from_slice(&buf);
        }
        Ok(())
    }
}

#[pymethods]
impl RustBackend {
    #[new]
    fn new() -> Self {
        Self {
            rng: fastrand::Rng::new(),
            salary_cap: 0.0,
            n_pos: 0,
            ids: vec![],
            salaries: vec![],
            fpts: vec![],
            pos_masks: vec![],
            pos_candidates: vec![],
            id_to_row: HashMap::new(),
            team_ids: vec![],
            max_per_team: None,
            min_teams: None,
        }
    }

    fn set_matrix(
        &mut self,
        m: &Bound<'_, PyAny>,
        pos_start_idx: usize,
        salary_cap: f64,
    ) -> PyResult<()> {
        let matrix = Self::extract_2d_f64(m)?;
        self.team_ids.clear();
        self.max_per_team = None;
        self.min_teams = None;
        if matrix.is_empty() {
            self.n_pos = 0;
            self.ids.clear();
            self.salaries.clear();
            self.fpts.clear();
            self.pos_masks.clear();
            self.pos_candidates.clear();
            self.id_to_row.clear();
            return Err(PyValueError::new_err("Player matrix cannot be empty"));
        }
        let n_cols = matrix[0].len();
        if n_cols <= pos_start_idx {
            return Err(PyValueError::new_err(
                "Player matrix has no position columns",
            ));
        }
        for (r_idx, r) in matrix.iter().enumerate() {
            if r.len() != n_cols {
                return Err(PyValueError::new_err(format!(
                    "Player matrix row {r_idx} has length {}, expected {n_cols}",
                    r.len()
                )));
            }
        }
        self.n_pos = n_cols - pos_start_idx;
        if self.n_pos > 64 {
            return Err(PyValueError::new_err("At most 64 position slots supported"));
        }
        self.salary_cap = salary_cap;

        let n_players = matrix.len();
        self.ids = Vec::with_capacity(n_players);
        self.salaries = Vec::with_capacity(n_players);
        self.fpts = Vec::with_capacity(n_players);
        self.pos_masks = Vec::with_capacity(n_players);
        self.pos_candidates = vec![Vec::new(); self.n_pos];
        self.id_to_row = HashMap::with_capacity(n_players);

        for (row_idx, row) in matrix.iter().enumerate() {
            let id = row[0] as i64;
            self.ids.push(id);
            self.salaries.push(row[1]);
            self.fpts.push(row[2]);
            self.id_to_row.insert(id, row_idx);

            let mut mask = 0u64;
            for j in 0..self.n_pos {
                if row[pos_start_idx + j] != 0.0 {
                    mask |= 1u64 << j;
                    self.pos_candidates[j].push(row_idx);
                }
            }
            self.pos_masks.push(mask);
        }
        Ok(())
    }

    #[pyo3(signature = (team_ids=None, max_players_per_team=None, min_teams=None))]
    fn set_team_constraints(
        &mut self,
        team_ids: Option<Vec<i64>>,
        max_players_per_team: Option<usize>,
        min_teams: Option<usize>,
    ) -> PyResult<()> {
        let Some(raw) = team_ids else {
            self.team_ids.clear();
            self.max_per_team = None;
            self.min_teams = None;
            return Ok(());
        };
        if max_players_per_team.is_none() && min_teams.is_none() {
            self.team_ids.clear();
            self.max_per_team = None;
            self.min_teams = None;
            return Ok(());
        }
        if !self.ids.is_empty() && raw.len() != self.ids.len() {
            return Err(PyValueError::new_err(format!(
                "team_ids length ({}) must match player count ({})",
                raw.len(),
                self.ids.len()
            )));
        }
        let mut conv = Vec::with_capacity(raw.len());
        for t in raw {
            if t < 0 {
                return Err(PyValueError::new_err(
                    "team_ids must be non-negative integers",
                ));
            }
            conv.push(t as u32);
        }
        self.team_ids = conv;
        self.max_per_team = max_players_per_team;
        self.min_teams = min_teams;
        Ok(())
    }

    fn create_random_lineups(&mut self, n_pop: usize) -> PyResult<Vec<Vec<i64>>> {
        if n_pop == 0 || self.n_pos == 0 {
            return Ok(vec![]);
        }
        let rows = self.create_random_rows(n_pop)?;
        Ok(self.rows_to_ids(&rows))
    }

    fn calc_scores(&self, lineups: &Bound<'_, PyAny>) -> PyResult<Vec<f64>> {
        let id_matrix = Self::extract_2d_i64(lineups)?;
        if id_matrix.is_empty() || self.n_pos == 0 {
            return Ok(vec![]);
        }
        let rows = self.ids_to_rows(&id_matrix)?;
        Ok(self.calc_scores_rows(&rows))
    }

    fn breed(
        &mut self,
        lineups: &Bound<'_, PyAny>,
        scores: &Bound<'_, PyAny>,
        n_breed: usize,
    ) -> PyResult<Vec<Vec<i64>>> {
        let id_matrix = Self::extract_2d_i64(lineups)?;
        let score_vec = Self::extract_1d_f64(scores)?;
        if id_matrix.is_empty() || score_vec.is_empty() || self.n_pos == 0 {
            return Ok(vec![]);
        }
        if score_vec.len() != id_matrix.len() {
            return Err(PyValueError::new_err(format!(
                "scores length ({}) must match lineups length ({})",
                score_vec.len(),
                id_matrix.len()
            )));
        }
        let rows = self.ids_to_rows(&id_matrix)?;
        let bred = self.breed_rows(&rows, &score_vec, n_breed);
        Ok(self.rows_to_ids(&bred))
    }

    fn mutate(&mut self, lineups: &Bound<'_, PyAny>, n_mutate: usize) -> PyResult<Vec<Vec<i64>>> {
        let id_matrix = Self::extract_2d_i64(lineups)?;
        if n_mutate == 0 || id_matrix.is_empty() || self.n_pos == 0 {
            return Ok(id_matrix);
        }
        let mut rows = self.ids_to_rows(&id_matrix)?;
        self.mutate_rows(&mut rows, n_mutate)?;
        Ok(self.rows_to_ids(&rows))
    }

    fn fit(
        &mut self,
        n_pop: usize,
        n_gen: usize,
        n_breed: usize,
        n_mutate: usize,
        n_compound: usize,
    ) -> PyResult<(Vec<Vec<i64>>, Vec<f64>)> {
        if n_pop == 0 || self.n_pos == 0 {
            return Ok((vec![], vec![]));
        }
        let mut rows = self.create_random_rows(n_pop)?;
        for r in 0..n_compound {
            let mut scores = self.calc_scores_rows(&rows);
            for _ in 0..n_gen {
                rows = self.breed_rows(&rows, &scores, n_breed);
                self.mutate_rows(&mut rows, n_mutate)?;
                scores = self.calc_scores_rows(&rows);
            }
            if r + 1 < n_compound {
                let extra = self.create_random_rows(n_pop)?;
                rows.extend_from_slice(&extra);
            }
        }
        let scores = self.calc_scores_rows(&rows);
        let ids = self.rows_to_ids(&rows);
        Ok((ids, scores))
    }
}

#[pymodule]
fn fantasy_ga_rs(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<RustBackend>()?;
    Ok(())
}
