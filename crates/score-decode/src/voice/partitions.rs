//! Simultaneous-chord voice partition enumeration, indexing metadata, and bounded LRU cache.

use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::{Arc, Mutex, OnceLock};

use score_domain::numeric::cmp_f64_numpy;

pub const CHORD_PARTITIONS_CACHE_MAXSIZE: usize = 4096;

/// One 3-lane voice partition `(g1, g2, g3)` of local chord indices `0..k_len`.
pub type ChordPartition = (Vec<usize>, Vec<usize>, Vec<usize>);

/// Deduplicated unique-subset metadata for O(U) lane scoring over chord partitions.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PartitionMeta {
    pub uniq_list: Vec<Vec<usize>>,
    pub used_u: [Vec<usize>; 3],
    pub parts_idx: Vec<[usize; 3]>,
}

/// Generate static candidate voice partitions of `k_len` notes across `{2, 3}` lanes.
pub fn generate_static_chord_partitions(k_len: usize, use_lane3: bool) -> Vec<ChordPartition> {
    let all_locs: Vec<usize> = (0..k_len).collect();
    let mut cands: Vec<ChordPartition> = Vec::new();
    let mut seen: HashSet<ChordPartition> = HashSet::new();

    let mut add_cand = |c1: Vec<usize>, c2: Vec<usize>, c3: Vec<usize>| {
        let key = (c1, c2, c3);
        if seen.insert(key.clone()) {
            cands.push(key);
        }
    };

    add_cand(all_locs.clone(), Vec::new(), Vec::new());
    add_cand(Vec::new(), all_locs.clone(), Vec::new());
    if k_len == 2 {
        add_cand(vec![0], vec![1], Vec::new());
        add_cand(vec![1], vec![0], Vec::new());
    } else if k_len == 3 {
        for (p1, p2) in [
            (vec![0], vec![1, 2]),
            (vec![1, 2], vec![0]),
            (vec![0, 1], vec![2]),
            (vec![2], vec![0, 1]),
            (vec![0, 2], vec![1]),
            (vec![1], vec![0, 2]),
        ] {
            add_cand(p1, p2, Vec::new());
        }
    } else {
        for split_k in 1..k_len {
            let g_hi = all_locs[..split_k].to_vec();
            let g_lo = all_locs[split_k..].to_vec();
            add_cand(g_hi.clone(), g_lo.clone(), Vec::new());
            if k_len <= 6 {
                add_cand(g_lo, g_hi, Vec::new());
            }
        }
    }

    if use_lane3 {
        add_cand(Vec::new(), Vec::new(), all_locs.clone());
        if k_len == 2 {
            add_cand(vec![0], Vec::new(), vec![1]);
            add_cand(Vec::new(), vec![0], vec![1]);
            add_cand(vec![1], Vec::new(), vec![0]);
            add_cand(Vec::new(), vec![1], vec![0]);
        } else if k_len == 3 {
            add_cand(vec![0], Vec::new(), vec![1, 2]);
            add_cand(vec![0, 1], Vec::new(), vec![2]);
            add_cand(Vec::new(), vec![0], vec![1, 2]);
            add_cand(Vec::new(), vec![0, 1], vec![2]);
            add_cand(vec![0], vec![1], vec![2]);
            add_cand(vec![0], vec![2], vec![1]);
            add_cand(vec![1], vec![0], vec![2]);
        } else {
            for split_k in 1..k_len {
                let g_hi = all_locs[..split_k].to_vec();
                let g_lo = all_locs[split_k..].to_vec();
                add_cand(g_hi.clone(), Vec::new(), g_lo.clone());
                add_cand(Vec::new(), g_hi, g_lo);
            }
            if k_len <= 6 {
                for s1 in 1..(k_len.saturating_sub(1)) {
                    for s2 in (s1 + 1)..k_len {
                        add_cand(
                            all_locs[..s1].to_vec(),
                            all_locs[s1..s2].to_vec(),
                            all_locs[s2..].to_vec(),
                        );
                    }
                }
            } else {
                add_cand(
                    all_locs[..1].to_vec(),
                    all_locs[1..k_len - 1].to_vec(),
                    all_locs[k_len - 1..].to_vec(),
                );
                let t1 = k_len / 3;
                let t2 = (2 * k_len) / 3;
                add_cand(
                    all_locs[..t1].to_vec(),
                    all_locs[t1..t2].to_vec(),
                    all_locs[t2..].to_vec(),
                );
            }
        }
    }

    cands
}

/// Generate dynamic chord partitions including duration-based long/short splits (`k_len >= 4`, `gd_ratio >= 1.8`).
pub fn generate_dynamic_chord_partitions(
    k_len: usize,
    use_lane3: bool,
    g_durs: &[f64],
) -> Vec<ChordPartition> {
    let all_locs: Vec<usize> = (0..k_len).collect();
    let mut cands: Vec<ChordPartition> = Vec::new();
    let mut seen: HashSet<ChordPartition> = HashSet::new();

    let mut add_cand = |c1: Vec<usize>, c2: Vec<usize>, c3: Vec<usize>| {
        let key = (c1, c2, c3);
        if seen.insert(key.clone()) {
            cands.push(key);
        }
    };

    add_cand(all_locs.clone(), Vec::new(), Vec::new());
    add_cand(Vec::new(), all_locs.clone(), Vec::new());
    for split_k in 1..k_len {
        let g_hi = all_locs[..split_k].to_vec();
        let g_lo = all_locs[split_k..].to_vec();
        add_cand(g_hi.clone(), g_lo.clone(), Vec::new());
        if k_len <= 6 {
            add_cand(g_lo, g_hi, Vec::new());
        }
    }

    let mut sorted_durs = g_durs.to_vec();
    sorted_durs.sort_by(|&a, &b| cmp_f64_numpy(a, b));
    let med_d = sorted_durs[k_len / 2];
    let mut g_long = Vec::new();
    let mut g_short = Vec::new();
    for (r, &d) in g_durs.iter().enumerate() {
        if d > med_d * 1.3 {
            g_long.push(r);
        } else {
            g_short.push(r);
        }
    }
    if !g_long.is_empty() && !g_short.is_empty() {
        add_cand(g_long.clone(), g_short.clone(), Vec::new());
        add_cand(g_short, g_long, Vec::new());
    }

    if use_lane3 {
        add_cand(Vec::new(), Vec::new(), all_locs.clone());
        for split_k in 1..k_len {
            let g_hi = all_locs[..split_k].to_vec();
            let g_lo = all_locs[split_k..].to_vec();
            add_cand(g_hi.clone(), Vec::new(), g_lo.clone());
            add_cand(Vec::new(), g_hi, g_lo);
        }
        if k_len <= 6 {
            for s1 in 1..(k_len.saturating_sub(1)) {
                for s2 in (s1 + 1)..k_len {
                    add_cand(
                        all_locs[..s1].to_vec(),
                        all_locs[s1..s2].to_vec(),
                        all_locs[s2..].to_vec(),
                    );
                }
            }
        } else {
            add_cand(
                all_locs[..1].to_vec(),
                all_locs[1..k_len - 1].to_vec(),
                all_locs[k_len - 1..].to_vec(),
            );
            let t1 = k_len / 3;
            let t2 = (2 * k_len) / 3;
            add_cand(
                all_locs[..t1].to_vec(),
                all_locs[t1..t2].to_vec(),
                all_locs[t2..].to_vec(),
            );
        }
    }

    cands
}

/// Index unique non-empty subsets `(g1, g2, g3)` across candidate partitions for O(U) lane scoring.
pub fn build_partition_meta(cands: &[ChordPartition]) -> PartitionMeta {
    let mut uniq_list: Vec<Vec<usize>> = vec![Vec::new()];
    let mut uniq_map: HashMap<Vec<usize>, usize> = HashMap::new();
    uniq_map.insert(Vec::new(), 0);

    let mut parts_idx = Vec::with_capacity(cands.len());
    let mut used1_s: HashSet<usize> = HashSet::new();
    let mut used2_s: HashSet<usize> = HashSet::new();
    let mut used3_s: HashSet<usize> = HashSet::new();

    let mut intern_subset = |sub: &[usize]| -> usize {
        if let Some(&id) = uniq_map.get(sub) {
            return id;
        }
        let id = uniq_list.len();
        let owned = sub.to_vec();
        uniq_map.insert(owned.clone(), id);
        uniq_list.push(owned);
        id
    };

    for (g1, g2, g3) in cands {
        let u1 = intern_subset(g1);
        let u2 = intern_subset(g2);
        let u3 = intern_subset(g3);
        if u1 != 0 {
            used1_s.insert(u1);
        }
        if u2 != 0 {
            used2_s.insert(u2);
        }
        if u3 != 0 {
            used3_s.insert(u3);
        }
        parts_idx.push([u1, u2, u3]);
    }

    let mut u1_v: Vec<usize> = used1_s.into_iter().collect();
    let mut u2_v: Vec<usize> = used2_s.into_iter().collect();
    let mut u3_v: Vec<usize> = used3_s.into_iter().collect();
    u1_v.sort_unstable();
    u2_v.sort_unstable();
    u3_v.sort_unstable();

    PartitionMeta {
        uniq_list,
        used_u: [u1_v, u2_v, u3_v],
        parts_idx,
    }
}

struct StaticCache {
    order: VecDeque<(usize, bool)>,
    map: HashMap<(usize, bool), Arc<(Vec<ChordPartition>, PartitionMeta)>>,
}

static STATIC_PART_CACHE: OnceLock<Mutex<StaticCache>> = OnceLock::new();

/// Return cached `(partitions, meta)` for `(k_len, use_lane3)` with bounded LRU eviction (`<= 4096`).
pub fn get_cached_static_partition_meta(
    k_len: usize,
    use_lane3: bool,
) -> Arc<(Vec<ChordPartition>, PartitionMeta)> {
    let lock = STATIC_PART_CACHE.get_or_init(|| {
        Mutex::new(StaticCache {
            order: VecDeque::new(),
            map: HashMap::new(),
        })
    });
    let key = (k_len, use_lane3);
    {
        let mut guard = lock.lock().unwrap();
        if let Some(entry) = guard.map.get(&key).cloned() {
            if let Some(pos) = guard.order.iter().position(|&k| k == key) {
                guard.order.remove(pos);
            }
            guard.order.push_back(key);
            return entry;
        }
    }

    let parts = generate_static_chord_partitions(k_len, use_lane3);
    let meta = build_partition_meta(&parts);
    let entry = Arc::new((parts, meta));

    let mut guard = lock.lock().unwrap();
    if let Some(existing) = guard.map.get(&key).cloned() {
        return existing;
    }
    guard.map.insert(key, entry.clone());
    guard.order.push_back(key);
    if guard.map.len() > CHORD_PARTITIONS_CACHE_MAXSIZE {
        if let Some(evict) = guard.order.pop_front() {
            guard.map.remove(&evict);
        }
    }
    entry
}
