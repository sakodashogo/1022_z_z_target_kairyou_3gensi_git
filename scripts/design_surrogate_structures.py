#!/usr/bin/env python3
"""
scripts/design_surrogate_structures.py

key_motifs.jsonで定義されたキーモチーフを効率的に再現する、
計算コストの低い単純な結晶構造（代理構造）を自動設計・探索し、
最適な構造をPOSCAR形式で出力するスクリプト。
"""
import sys
import json
from pathlib import Path
import argparse
import numpy as np
from itertools import combinations, product, permutations
# import shutil # shutilは未使用なので削除
from collections import defaultdict
from typing import Dict, List, Tuple
from tqdm import tqdm
import random
import io # ファイル出力用にioをインポート

# --- ASE (Atomic Simulation Environment) のインポート ---
try:
    from ase import Atoms
    from ase.build import bulk, surface, molecule # surface, moleculeを追加
    from ase.spacegroup import crystal # crystalを追加
    from ase.io import read, write
    from ase.data import covalent_radii, atomic_numbers
    from ase.calculators.lj import LennardJones
    from ase.optimize import BFGS
    from ase.filters import ExpCellFilter
except ImportError:
    print("Error: ASE is required for this script. Please install it (`pip install ase`).", file=sys.stderr)
    sys.exit(1)

# --- プロジェクトルートを解決し、sys.pathに追加 ---
project_root = Path(__file__).resolve().parents[1]
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from hdnnp import config as hdnnp_config

# --- ANSIカラーコード ---
RESET = "\033[0m"
BOLD = "\033[1m"
GREEN = "\033[32m"
YELLOW = "\033[33m"
RED = "\033[31m"
CYAN = "\033[36m"

# log関数 (ファイルハンドルを受け取れるように変更済み)
def log(message, level="INFO", file_handle=None):
    colors = {"INFO": GREEN, "WARN": YELLOW, "ERROR": RED, "DEBUG": CYAN}
    log_entry = f"{colors.get(level, RESET)}[{level}]{RESET} {message}"
    tqdm.write(log_entry, file=sys.stderr)
    if file_handle:
        plain_message = f"[{level}] {message}"
        file_handle.write(plain_message + '\n')

# get_geometry_from_atoms 関数 (変更なし)
def get_geometry_from_atoms(atoms: Atoms) -> Tuple[Dict[str, List[float]], Dict[str, List[float]]]:
    """
    ASE Atomsオブジェクトから原子間距離と結合角を計算する。
    """
    distances = defaultdict(list)
    angles = defaultdict(list)
    symbols = atoms.get_chemical_symbols()
    n_atoms = len(atoms)

    all_dists = atoms.get_all_distances(mic=True)
    for i, j in combinations(range(n_atoms), 2):
        pair_name = "-".join(sorted([symbols[i], symbols[j]]))
        distances[pair_name].append(all_dists[i, j])

    for j in range(n_atoms):
        neighbors = [i for i in range(n_atoms) if i != j]
        if len(neighbors) < 2:
            continue
        for i, k in combinations(neighbors, 2):
            angle = atoms.get_angle(i, j, k, mic=True)
            center_species = symbols[j]
            neighbor_species = sorted([symbols[i], symbols[k]])
            triplet_name = f"{'-'.join(neighbor_species)}-({center_species})"
            angles[triplet_name].append(angle)
    return distances, angles

# score_structure 関数 (原子数での正規化を削除済み)
def score_structure(atoms: Atoms, target_motifs: dict, structure_name: str, file_handle=None) -> float:
    """
    候補構造がターゲットモチーフをどれだけ含んでいるかに基づいてスコアを計算する。
    原子が近すぎる構造にはペナルティを課す。
    """
    if len(atoms) == 0:
        return 0.0

    distances, angles = get_geometry_from_atoms(atoms)
    score = 0.0
    min_dist_penalty = 0.0
    close_pairs_info = []

    all_dists = atoms.get_all_distances(mic=True)
    symbols = atoms.get_chemical_symbols()
    for i, j in combinations(range(len(atoms)), 2):
        min_allowed_dist = (covalent_radii[atomic_numbers[symbols[i]]] + covalent_radii[atomic_numbers[symbols[j]]]) * 0.85
        if all_dists[i, j] < min_allowed_dist:
            penalty_value = 100 * (min_allowed_dist - all_dists[i, j])
            min_dist_penalty += penalty_value
            close_pairs_info.append(f"  - Atoms {i}({symbols[i]})-{j}({symbols[j]}): dist={all_dists[i, j]:.3f}Å < {min_allowed_dist:.3f}Å (Penalty: {-penalty_value:.2f})")

    if min_dist_penalty > 0:
        penalty_msg = f"Applying penalty {-min_dist_penalty:.2f} for close atoms in structure '{structure_name}':"
        log(penalty_msg, level="DEBUG", file_handle=file_handle)
        for pair_info in close_pairs_info:
            log(pair_info, level="DEBUG", file_handle=file_handle)
    score -= min_dist_penalty

    motif_contributions = []
    for motif in target_motifs.get("target_distances", []):
        count = sum(1 for d in distances.get(motif["pair"], []) if motif["range"][0] <= d < motif["range"][1])
        if count > 0:
            contribution = motif["score"] * count
            score += contribution
            motif_contributions.append(f"  - Dist '{motif['pair']}' [{motif['range'][0]:.2f}-{motif['range'][1]:.2f}]: count={count}, score_contrib={contribution:+.2f}")

    for motif in target_motifs.get("target_angles", []):
        count = sum(1 for a in angles.get(motif["triplet"], []) if motif["range"][0] <= a < motif["range"][1])
        if count > 0:
            contribution = motif["score"] * count
            score += contribution
            motif_contributions.append(f"  - Angle '{motif['triplet']}' [{motif['range'][0]:.1f}-{motif['range'][1]:.1f}]: count={count}, score_contrib={contribution:+.2f}")

    # 原子数での正規化を削除
    final_score = score

    if motif_contributions:
        log(f"Motif contributions for '{structure_name}':", level="DEBUG", file_handle=file_handle)
        for contrib_info in motif_contributions:
            log(contrib_info, level="DEBUG", file_handle=file_handle)

    return final_score


# === 構造生成関数の大幅な拡張 ===

def generate_elemental_candidates(species_list: List[str]):
    """1) 元素金属・単体の代表相"""
    crystal_structures = ['fcc', 'bcc', 'hcp', 'sc', 'diamond', 'a7', 'a10', 'a11', 'a12'] # 基本格子+α
    lattice_constants = np.linspace(2.5, 6.0, 10) # 範囲と刻みを調整
    log("Generating 1-component candidates (Elemental Phases)...", level="DEBUG")

    for crystal, element, a in product(crystal_structures, species_list, lattice_constants):
        try:
            atoms = None; name_suffix = f"{element}_{crystal}_a{a:.2f}"
            if crystal == 'hcp':
                # HCPのc/a比バリエーション
                for ca_ratio in [1.587, 1.633, 1.8]: # Mg, Ideal, Zn
                    atoms = bulk(element, 'hcp', a=a, c=a*ca_ratio)
                    yield atoms, f"{element}_{crystal}_a{a:.2f}_ca{ca_ratio:.3f}"
            elif crystal == 'a7': # As型 (Rhombohedral) - ASE bulkは直接サポートしない場合あり
                # ase.spacegroup.crystal を使う例 (パラメータはAsの例)
                atoms = crystal('As', basis=[(0.226, 0.226, 0.226)], spacegroup=166,
                                cellpar=[4.13, 4.13, 4.13, 58.0, 58.0, 58.0])
                atoms.set_chemical_symbols([element] * len(atoms)) # 記号置換
                atoms.set_cell(atoms.cell * (a/4.13), scale_atoms=True) # 格子定数スケーリング
                yield atoms, f"{element}_A7_scaled_a{a:.2f}"
            elif crystal == 'a10': # β-Sn (Tetragonal)
                 atoms = bulk(element, crystalstructure='a10', a=a, c=a*0.546) # c/a比はSnの例
                 yield atoms, f"{element}_A10_a{a:.2f}"
            # A11(α-Mn), A12(α-U), ω相はASE bulkで直接生成が難しいため、ここでは省略
            # 必要であれば ase.spacegroup.crystal で定義する
            else:
                atoms = bulk(element, crystalstructure=crystal, a=a, cubic=(crystal in ['fcc','bcc','sc','diamond']))
                if atoms: yield atoms, name_suffix
        except Exception as e:
            # print(f"DEBUG: Failed generating {crystal} for {element} with a={a:.2f}: {e}") # デバッグ用
            continue

def generate_simple_prototype_candidates(species_list: List[str]):
    """2) 単純原型構造 (二元系中心)"""
    lattice_constants = np.linspace(3.0, 7.0, 10)
    log("Generating 2-component candidates (Simple Prototypes)...", level="DEBUG")
    if len(species_list) < 2: return

    for (el1, el2), a in product(combinations(species_list, 2), lattice_constants):
        # 1:1 化学量論
        for crystal_type in ['rocksalt', 'cscl', 'zincblende', 'wurtzite', 'nias']:
            try:
                atoms = None; name_suffix = f"{el1}{el2}_{crystal_type}_a{a:.2f}"
                if crystal_type == 'wurtzite':
                    # Wurtziteはc/a比が必要な場合がある
                    atoms = bulk(f'{el1}{el2}', crystalstructure=crystal_type, a=a, c=a*1.633)
                elif crystal_type == 'nias':
                    # NiAsもc/a比が必要
                    atoms = bulk(f'{el1}{el2}', crystalstructure=crystal_type, a=a, c=a*1.3) # 例
                else:
                    atoms = bulk(f'{el1}{el2}', crystalstructure=crystal_type, a=a, cubic=(crystal_type != 'wurtzite'))
                if atoms: yield atoms, name_suffix
                # 逆組成も試す
                if crystal_type not in ['cscl']: # CsClは逆でも同じ
                     atoms_rev = atoms.copy(); atoms_rev.set_chemical_symbols([el2 if s==el1 else el1 for s in atoms.get_chemical_symbols()])
                     yield atoms_rev, f"{el2}{el1}_{crystal_type}_a{a:.2f}"

            except Exception as e:
                # print(f"DEBUG: Failed generating {crystal_type} for {el1}{el2} with a={a:.2f}: {e}")
                continue

        # 1:2 or 2:1 化学量論
        for crystal_type in ['fluorite', 'rutile']: # anti-fluoriteはfluoriteの記号入れ替えで表現
            try:
                # 1:2
                stoich = f'{el1}{el2}2'; name_suffix = f"{stoich}_{crystal_type}_a{a:.2f}"
                if crystal_type == 'rutile':
                    atoms = bulk(stoich, crystalstructure='rutile', a=a, c=a*0.644) # TiO2の例
                else: # fluorite
                    atoms = bulk(stoich, crystalstructure='fluorite', a=a, cubic=True)
                if atoms: yield atoms, name_suffix

                # 2:1 (anti-fluorite含む)
                stoich_rev = f'{el2}{el1}2'; name_suffix_rev = f"{stoich_rev}_{crystal_type}_a{a:.2f}"
                if crystal_type == 'rutile':
                     atoms_rev = bulk(stoich_rev, crystalstructure='rutile', a=a, c=a*0.644)
                else: # anti-fluorite
                     atoms_rev = bulk(stoich_rev, crystalstructure='fluorite', a=a, cubic=True)
                if atoms_rev: yield atoms_rev, name_suffix_rev

            except Exception as e:
                # print(f"DEBUG: Failed generating {crystal_type} for {el1}{el2}2/{el2}{el1}2 with a={a:.2f}: {e}")
                continue

        # 2:3 or 3:2 化学量論 (Corundum)
        try:
             stoich = f'{el1}2{el2}3'; name_suffix = f"{stoich}_corundum_a{a:.2f}"
             # Corundum は Hexagonal 設定が必要な場合あり
             atoms = bulk(stoich, crystalstructure='corundum', a=a, c=a*2.7) # Al2O3の例
             if atoms: yield atoms, name_suffix
             stoich_rev = f'{el2}2{el1}3'; name_suffix_rev = f"{stoich_rev}_corundum_a{a:.2f}"
             atoms_rev = bulk(stoich_rev, crystalstructure='corundum', a=a, c=a*2.7)
             if atoms_rev: yield atoms_rev, name_suffix_rev
        except Exception as e:
             # print(f"DEBUG: Failed generating Corundum for {el1}2{el2}3/{el2}2{el1}3 with a={a:.2f}: {e}")
             pass

def generate_intermetallic_candidates(species_list: List[str]):
    """3) 金属間化合物の規則相・ホイスラー群"""
    lattice_constants = np.linspace(3.5, 6.5, 8)
    log("Generating candidates (Intermetallics & Heuslers)...", level="DEBUG")

    # L10, L12
    if len(species_list) >= 2:
        for (el1, el2), a in product(combinations(species_list, 2), lattice_constants):
            try: # L10 (CuAu)
                atoms = bulk(f'{el1}{el2}', 'L1_0', a=a)
                yield atoms, f"{el1}{el2}_L10_a{a:.2f}"
            except Exception: pass
            try: # L12 (Cu3Au)
                atoms1 = bulk(f'{el1}3{el2}', 'L1_2', a=a)
                yield atoms1, f"{el1}3{el2}_L12_a{a:.2f}"
                atoms2 = bulk(f'{el2}3{el1}', 'L1_2', a=a)
                yield atoms2, f"{el2}3{el1}_L12_a{a:.2f}"
            except Exception: pass

    # D03, D022, D019 (主に 1:3 化学量論)
    if len(species_list) >= 2:
         for (el1, el2), a in product(combinations(species_list, 2), lattice_constants):
             # D03 (BiF3 type, often A3B)
             try:
                 atoms = bulk(f'{el1}3{el2}', 'D0_3', a=a); yield atoms, f"{el1}3{el2}_D03_a{a:.2f}"
             except Exception: pass
             try:
                 atoms = bulk(f'{el2}3{el1}', 'D0_3', a=a); yield atoms, f"{el2}3{el1}_D03_a{a:.2f}"
             except Exception: pass
             # D022 (Al3Ti type, Tetragonal)
             try: # ASE bulk() needs formula and type, e.g., 'Al3Ti'
                 # D022は組成式指定で動作する場合がある
                 atoms = bulk(f'{el1}3{el2}', crystalstructure='D0_22', a=a, c=a*2.0) # c/a比は例
                 yield atoms, f"{el1}3{el2}_D022_a{a:.2f}"
             except Exception: pass
             try:
                 atoms = bulk(f'{el2}3{el1}', crystalstructure='D0_22', a=a, c=a*2.0)
                 yield atoms, f"{el2}3{el1}_D022_a{a:.2f}"
             except Exception: pass
             # D019 (Ni3Sn type, Hexagonal)
             try:
                  atoms = bulk(f'{el1}3{el2}', crystalstructure='D0_19', a=a, c=a*0.8) # c/a比は例
                  yield atoms, f"{el1}3{el2}_D019_a{a:.2f}"
             except Exception: pass
             try:
                  atoms = bulk(f'{el2}3{el1}', crystalstructure='D0_19', a=a, c=a*0.8)
                  yield atoms, f"{el2}3{el1}_D019_a{a:.2f}"
             except Exception: pass


    # Heusler (L21, C1b)
    if len(species_list) >= 3:
        for (el1, el2, el3), a in product(permutations(species_list, 3), lattice_constants):
            try: # L21 (Full Heusler, X2YZ)
                atoms = bulk(f'{el1}2{el2}{el3}', 'L2_1', a=a)
                yield atoms, f"{el1}2{el2}{el3}_L21_a{a:.2f}"
            except Exception: pass
            try: # C1b (Half Heusler, XYZ)
                atoms = bulk(f'{el1}{el2}{el3}', 'C1b', a=a)
                yield atoms, f"{el1}{el2}{el3}_C1b_a{a:.2f}"
            except Exception: pass
            # Inverse Heuslerは C1b や L21 と同じ空間群だが占有サイトが異なる。
            # ASE bulkで直接指定は難しい。必要ならcrystal()で定義。

    # L11 (CuPt) - L10に似ているが R-3m 空間群
    # ASE bulkで直接生成は難しい。必要ならcrystal()で定義。

def generate_tcp_candidates(species_list: List[str]):
    """4) TCP（Frank–Kasper）・関連相"""
    lattice_constants_a = np.linspace(4.0, 9.0, 5)
    lattice_constants_c = np.linspace(4.0, 9.0, 5)
    log("Generating candidates (TCP Phases)...", level="DEBUG")

    if len(species_list) < 2: return

    for (el1, el2), a, c in product(combinations(species_list, 2), lattice_constants_a, lattice_constants_c):
        # A15 (Cr3Si type)
        try:
            atoms1 = bulk(f'{el1}3{el2}', 'A15', a=a)
            yield atoms1, f"{el1}3{el2}_A15_a{a:.2f}"
        except Exception: pass
        try:
            atoms2 = bulk(f'{el2}3{el1}', 'A15', a=a)
            yield atoms2, f"{el2}3{el1}_A15_a{a:.2f}"
        except Exception: pass

        # Sigma phase (D8_b) - Tetragonal, 30 atoms/cell. ASE bulk直接サポートなし。
        # Chi phase (A12, α-Mn type) - Cubic, 58 atoms/cell. A11と関連。ASE bulk直接サポートなし。
        # Mu phase (D8_5) - Rhombohedral, 13 atoms/cell. ASE bulk直接サポートなし。
        # => これらは複雑なため crystal() での定義が必要。

def generate_laves_candidates(species_list: List[str]):
    """12) ラーベス相（C14/C15/C36）"""
    lattice_constants = np.linspace(4.0, 8.0, 8)
    log("Generating candidates (Laves Phases)...", level="DEBUG")
    if len(species_list) < 2: return

    for (el1, el2), a in product(combinations(species_list, 2), lattice_constants):
        # AB2 化学量論
        stoich = f'{el1}{el2}2'
        stoich_rev = f'{el2}{el1}2'
        try: # C14 (MgZn2, Hexagonal)
            atoms = bulk(stoich, 'C14', a=a, c=a*1.633)
            yield atoms, f"{stoich}_C14_a{a:.2f}"
        except Exception: pass
        try:
            atoms_rev = bulk(stoich_rev, 'C14', a=a, c=a*1.633)
            yield atoms_rev, f"{stoich_rev}_C14_a{a:.2f}"
        except Exception: pass
        try: # C15 (MgCu2, Cubic FCC)
            atoms = bulk(stoich, 'C15', a=a)
            yield atoms, f"{stoich}_C15_a{a:.2f}"
        except Exception: pass
        try:
            atoms_rev = bulk(stoich_rev, 'C15', a=a)
            yield atoms_rev, f"{stoich_rev}_C15_a{a:.2f}"
        except Exception: pass
        # C36 (MgNi2, Hexagonal) - ASE bulk 直接サポートなし。

# === 他の構造グループの生成関数（必要に応じて追加） ===
# 例: ペロブスカイト、スピネルなど。多くは ase.spacegroup.crystal での定義が必要になる。
# def generate_perovskite_candidates(species_list: List[str]): ...
# def generate_spinel_candidates(species_list: List[str]): ...

# --- ここまで構造生成関数の拡張 ---


# get_covalent_radius 関数 (変更なし)
def get_covalent_radius(symbol: str) -> float:
    try: return covalent_radii[atomic_numbers[symbol]]
    except (KeyError, IndexError): return 1.2

# build_cluster_from_motifs 関数 (変更なし)
def build_cluster_from_motifs(top_motifs: List[Dict], box_size: float = 20.0, max_atoms: int = 50) -> Tuple[Atoms, str]:
    """
    スコア上位の複数のキーモチーフを順次満たすようにクラスタを生成する。
    """
    log("Building cluster directly from top motifs...", level="INFO")
    if not top_motifs: raise ValueError("Top motifs list is empty.")

    atoms = Atoms(cell=[box_size, box_size, box_size], pbc=True)
    name_parts = []
    added_motif_identifiers = set()

    # 1. 最初のモチーフを配置
    initial_motif = top_motifs[0]
    motif_id = f"{initial_motif['type']}_{initial_motif.get('pair', initial_motif.get('triplet'))}_{initial_motif['range'][0]:.2f}_{initial_motif['range'][1]:.2f}"
    if initial_motif['type'] == 'distance':
        pair = initial_motif["pair"]; dist = np.mean(initial_motif["range"]); el1, el2 = pair.split('-')
        atoms.extend(Atoms([el1, el2], positions=[(0, 0, 0), (dist, 0, 0)])); name_parts.append(f"{pair}_d{dist:.2f}")
        added_motif_identifiers.add(motif_id)
    elif initial_motif['type'] == 'angle':
        triplet_str = initial_motif["triplet"]; angle_deg = np.mean(initial_motif["range"]); angle_rad = np.deg2rad(angle_deg)
        parts = triplet_str.replace('(', '').replace(')', '').split('-'); center_el, neighbor_els = parts[-1], parts[:-1]
        d = np.mean([get_covalent_radius(s) for s in [center_el] + neighbor_els]) * 2.0
        pos1 = [d, 0, 0]; pos2 = [d * np.cos(angle_rad), d * np.sin(angle_rad), 0]
        atoms.extend(Atoms([neighbor_els[0], center_el, neighbor_els[1]], positions=[pos1, (0, 0, 0), pos2])); name_parts.append(f"{triplet_str}_a{angle_deg:.1f}")
        added_motif_identifiers.add(motif_id)
    atoms.center(about=(box_size/2, box_size/2, box_size/2))

    # 2. 残りのモチーフを追加
    num_placement_attempts = 100
    added_count = 0
    for motif in top_motifs[1:]:
        if len(atoms) >= max_atoms: break
        motif_id = f"{motif['type']}_{motif.get('pair', motif.get('triplet'))}_{motif['range'][0]:.2f}_{motif['range'][1]:.2f}"
        if motif_id in added_motif_identifiers: continue

        added_this_motif = False
        for _ in range(num_placement_attempts):
            if not len(atoms): continue
            anchor_idx = np.random.randint(len(atoms)); anchor_symbol = atoms.get_chemical_symbols()[anchor_idx]
            anchor_pos = atoms.positions[anchor_idx]
            pos_to_add, new_atom_symbol = None, None
            try:
                if motif['type'] == 'distance':
                    pair_elements = motif['pair'].split('-'); target_dist = np.mean(motif['range'])
                    if anchor_symbol == pair_elements[0]: new_atom_symbol = pair_elements[1]
                    elif anchor_symbol == pair_elements[1]: new_atom_symbol = pair_elements[0]
                    else: continue
                    rand_vec = np.random.randn(3); norm = np.linalg.norm(rand_vec)
                    if norm < 1e-6: continue
                    rand_vec /= norm; pos_to_add = anchor_pos + rand_vec * target_dist
                elif motif['type'] == 'angle':
                    triplet_parts = motif['triplet'].replace('(', '').replace(')', '').split('-'); center_el, neighbor_els = triplet_parts[-1], triplet_parts[:-1]
                    target_angle_rad = np.deg2rad(np.mean(motif['range']))
                    if anchor_symbol != center_el: continue
                    potential_neighbors = []
                    current_symbols = atoms.get_chemical_symbols()
                    for i in range(len(atoms)):
                        if i == anchor_idx or current_symbols[i] not in neighbor_els: continue
                        dist_vec = atoms.positions[i] - anchor_pos
                        dist_vec -= atoms.cell.scaled_positions(dist_vec).round() @ atoms.cell
                        cutoff_dist = (get_covalent_radius(anchor_symbol) + get_covalent_radius(current_symbols[i])) * 1.5
                        if np.linalg.norm(dist_vec) < cutoff_dist: potential_neighbors.append(i)
                    if not potential_neighbors: continue
                    neighbor_idx = random.choice(potential_neighbors); neighbor_symbol = current_symbols[neighbor_idx]
                    new_atom_symbol = next((s for s in neighbor_els if s != neighbor_symbol), neighbor_els[0])
                    v1 = atoms.positions[neighbor_idx] - anchor_pos
                    v1 -= atoms.cell.scaled_positions(v1).round() @ atoms.cell
                    norm_v1 = np.linalg.norm(v1)
                    if norm_v1 < 1e-6: continue
                    axis = np.cross(v1, np.random.randn(3)); norm_axis = np.linalg.norm(axis)
                    if norm_axis < 1e-6: axis = np.cross(v1, [0,0,1]); norm_axis = np.linalg.norm(axis)
                    if norm_axis < 1e-6: axis = np.cross(v1, [0,1,0]); norm_axis = np.linalg.norm(axis)
                    if norm_axis < 1e-6: continue
                    axis /= norm_axis
                    v_perp = np.cross(v1, axis); v_perp /= np.linalg.norm(v_perp)
                    target_dist_new = (get_covalent_radius(anchor_symbol) + get_covalent_radius(new_atom_symbol))
                    v_new = target_dist_new * ( (v1 / norm_v1) * np.cos(target_angle_rad) + v_perp * np.sin(target_angle_rad) )
                    pos_to_add = anchor_pos + v_new
            except Exception as e_pos:
                 log(f"Error calculating position for motif {motif_id}: {e_pos}", level="DEBUG")
                 continue
            if pos_to_add is not None and new_atom_symbol is not None:
                too_close = False; min_dist_allowed_factor = 0.80
                for existing_idx, existing_pos in enumerate(atoms.positions):
                    dist_vec = pos_to_add - existing_pos
                    dist_vec -= atoms.cell.scaled_positions(dist_vec).round() @ atoms.cell
                    dist_sq = np.dot(dist_vec, dist_vec)
                    min_r1 = get_covalent_radius(new_atom_symbol); min_r2 = get_covalent_radius(atoms.get_chemical_symbols()[existing_idx])
                    min_dist_allowed = (min_r1 + min_r2) * min_dist_allowed_factor
                    if dist_sq < min_dist_allowed**2: too_close = True; break
                if not too_close:
                    atoms.append(new_atom_symbol); atoms.positions[-1] = pos_to_add % np.diag(atoms.cell)
                    added_this_motif = True; break
        if added_this_motif:
            name_parts.append(motif.get('pair', motif.get('triplet')).replace('(','').replace(')',''))
            added_motif_identifiers.add(motif_id); added_count += 1

    log(f"Added {added_count} motifs to the initial cluster.", level="INFO")
    unique_name_parts = []; seen_parts = set()
    for part in name_parts:
        if part not in seen_parts: unique_name_parts.append(part); seen_parts.add(part)
    name = "cluster_from_" + "_".join(unique_name_parts[:4])
    return atoms, name


def main():
    parser = argparse.ArgumentParser(description="Design surrogate structures to match key motifs.")
    parser.add_argument('--checkpoint-dir', '-c', type=Path, required=True, help="Path to the experiment's checkpoint directory containing key_motifs.json.")
    args = parser.parse_args()

    score_log_file_handle = None
    score_log_path = args.checkpoint_dir / "template_scores.log"
    try:
        score_log_path.parent.mkdir(parents=True, exist_ok=True)
        score_log_file_handle = io.open(score_log_path, 'w', encoding='utf-8')
        log(f"Logging all template scores to: {score_log_path}", file_handle=score_log_file_handle) # ファイルにもログ開始を記録
    except IOError as e:
        log(f"Could not open score log file {score_log_path}: {e}", level="ERROR")
        score_log_file_handle = None

    log("Using scoring function 'score_structure' based on the formula:", file_handle=score_log_file_handle)
    log("  Score(S) = [ Σ_{m_d ∈ TargetDistances} Count(m_d, S) * Score(m_d)", file_handle=score_log_file_handle) # 正規化削除
    log("             + Σ_{m_a ∈ TargetAngles} Count(m_a, S) * Score(m_a) ]", file_handle=score_log_file_handle)
    log("             - Penalty(S)", file_handle=score_log_file_handle)
    log("  Where:", file_handle=score_log_file_handle)
    log("    S: Candidate structure", file_handle=score_log_file_handle)
    # log("    N_atoms: Number of atoms in S", file_handle=score_log_file_handle) # N_atoms 削除
    log("    TargetDistances/Angles: Set of target distance/angle motifs from key_motifs.json", file_handle=score_log_file_handle)
    log("    Count(m, S): Number of times motif m occurs in structure S", file_handle=score_log_file_handle)
    log("    Score(m): The 'score' value for motif m from key_motifs.json", file_handle=score_log_file_handle)
    log("    Penalty(S): Penalty term applied if atoms in S are too close", file_handle=score_log_file_handle)

    key_motifs_path = args.checkpoint_dir / "key_motifs.json"
    output_dir = args.checkpoint_dir / "dft_candidates"
    output_dir.mkdir(parents=True, exist_ok=True)
    if not key_motifs_path.exists(): sys.exit(log(f"Error: key_motifs.json not found in '{args.checkpoint_dir}'. Please run extract_key_motifs.py first.", level="ERROR", file_handle=score_log_file_handle))
    with open(key_motifs_path, 'r', encoding='utf-8') as f: target_motifs = json.load(f)
    with open(args.checkpoint_dir / "config_used.json", 'r', encoding='utf-8') as f: config_data = json.load(f)
    SPECIES = config_data.get('SPECIES', [])
    if not SPECIES: sys.exit(log("Error: SPECIES not defined in config_used.json.", level="ERROR", file_handle=score_log_file_handle))

    # --- ▼▼▼ 必須原子種の特定 ▼▼▼ ---
    required_elements = set()
    for motif in target_motifs.get("target_distances", []):
        elements = motif["pair"].split('-')
        required_elements.update(elements)
    for motif in target_motifs.get("target_angles", []):
        elements = motif["triplet"].replace('(', '').replace(')', '').split('-')
        required_elements.update(elements)

    log(f"Required elements based on key motifs: {required_elements}", "INFO", file_handle=score_log_file_handle)
    # --- ▲▲▲ 必須原子種の特定ここまで ▲▲▲ ---

    log("Starting surrogate structure design and search...", file_handle=score_log_file_handle)

    best_structure, best_score, best_name = None, -np.inf, ""

    # === 候補構造生成器のリスト ===
    candidate_generators = [
        generate_elemental_candidates(SPECIES),
        generate_simple_prototype_candidates(SPECIES),
        generate_intermetallic_candidates(SPECIES),
        generate_tcp_candidates(SPECIES),
        generate_laves_candidates(SPECIES),
        # generate_perovskite_candidates(SPECIES), # 必要に応じて追加
        # generate_spinel_candidates(SPECIES),   # 必要に応じて追加
    ]

    # === 全てのテンプレートを探索 ===
    log("Step 1: Searching all crystal templates...", "INFO", file_handle=score_log_file_handle)
    total_candidates = 0 # カウンタを追加
    scored_candidates = 0 # スコア計算された候補のカウンタ
    for generator_func in candidate_generators:
        generator_name = generator_func.__name__.replace('generate_', '').replace('_candidates', '')
        log(f"  -> Scoring templates from: {generator_name}", "INFO", file_handle=score_log_file_handle)
        pbar_desc = f"Scoring {generator_name}"
        try:
            candidate_count_in_gen = 0
            for atoms, name in tqdm(generator_func, desc=pbar_desc):
                candidate_count_in_gen += 1
                total_candidates += 1

                # ▼▼▼ フィルタリング処理を追加 ▼▼▼
                structure_elements = set(atoms.get_chemical_symbols())
                if not required_elements.issubset(structure_elements):
                    log(f"Skipping '{name}': Does not contain all required elements {required_elements}. Found: {structure_elements}", "DEBUG", file_handle=score_log_file_handle)
                    if score_log_file_handle: # スキップしたこともログに残す
                        score_log_file_handle.write(f"Candidate: {name}, Score: SKIPPED (missing required elements)\n")
                    continue # 次の候補へ
                # ▲▲▲ フィルタリング処理ここまで ▲▲▲

                # 緩和処理 (LennardJonesで軽く緩和)
                relaxed_atoms = atoms.copy()
                try:
                    relaxed_atoms.calc = LennardJones() # 簡単なポテンシャルで事前緩和
                    uf = ExpCellFilter(relaxed_atoms)
                    opt = BFGS(uf, logfile=None) # ログファイルは不要
                    opt.run(fmax=1.0, steps=15) # 軽い緩和なので閾値は緩め、ステップ数も少なめ
                except Exception as e:
                    log(f"Pre-relaxation failed for {name}: {e}", level="WARN", file_handle=score_log_file_handle)
                    relaxed_atoms = atoms # 元の構造に戻す

                # スコア計算
                score = score_structure(relaxed_atoms, target_motifs, name, file_handle=score_log_file_handle)
                scored_candidates += 1 # スコア計算した候補をカウント

                # スコアログファイルに書き込み (ファイルハンドルがあれば)
                if score_log_file_handle:
                    score_log_file_handle.write(f"Candidate: {name}, Score: {score:.4f}\n")

                # ベストスコア更新
                if score > best_score:
                    best_score = score
                    best_structure = relaxed_atoms.copy() # copy()で保存
                    best_name = name
                    log(f"  ** New best template found: {best_name} (Score: {best_score:.4f}) **", "INFO", file_handle=score_log_file_handle)

            if candidate_count_in_gen == 0:
                 log(f"  -> No candidates generated by {generator_name}.", "DEBUG", file_handle=score_log_file_handle)

        except Exception as gen_e:
             log(f"Error during candidate generation for {generator_name}: {gen_e}", "ERROR", file_handle=score_log_file_handle)
             continue # 次のジェネレータへ

    # ログメッセージを修正
    log(f"Finished searching {total_candidates} template structures. Scored {scored_candidates} candidates containing required elements.", "INFO", file_handle=score_log_file_handle)
    log(f"Best score from templates: {best_score:.4f} ({best_name})", "INFO", file_handle=score_log_file_handle)


    # --- ステップ2: クラスタ生成・評価 (ログ出力変更済み) ---
    log("Step 2: Building and scoring a direct cluster from key motifs...", "INFO", file_handle=score_log_file_handle)
    best_cluster_structure, best_cluster_score, best_cluster_name = None, -np.inf, ""
    all_motifs = target_motifs.get("target_distances", []) + target_motifs.get("target_angles", [])
    if not all_motifs:
        log("No key motifs found. Cannot generate a cluster.", level="WARN", file_handle=score_log_file_handle)
    else:
        all_motifs.sort(key=lambda x: x.get("score", 0), reverse=True)
        try:
            cluster_structure, cluster_name = build_cluster_from_motifs(all_motifs[:10], max_atoms=30)
            relaxed_cluster = cluster_structure.copy()
            try:
                relaxed_cluster.calc = LennardJones()
                opt = BFGS(relaxed_cluster, logfile=None)
                opt.run(fmax=1.0, steps=20)
            except Exception as e:
                log(f"Pre-relaxation failed for cluster {cluster_name}: {e}", level="WARN", file_handle=score_log_file_handle)
                relaxed_cluster = cluster_structure
            cluster_score = score_structure(relaxed_cluster, target_motifs, cluster_name, file_handle=score_log_file_handle)
            log(f"  - Candidate (Cluster): '{cluster_name}', Score: {cluster_score:.4f}", level="INFO", file_handle=score_log_file_handle)
            # クラスタのスコアをログファイルに追記
            if score_log_file_handle:
                score_log_file_handle.write(f"Candidate: {cluster_name}, Score: {cluster_score:.4f}\n")
            # ベストスコア更新（テンプレート探索の結果と比較）
            if cluster_score > best_score:
                best_score = cluster_score
                best_structure = relaxed_cluster.copy()
                best_name = cluster_name
                log(f"  ** New best structure found (Cluster): {best_name} (Score: {best_score:.4f}) **", "INFO", file_handle=score_log_file_handle)

        except Exception as e:
            log(f"Failed to build cluster directly: {e}", level="ERROR", file_handle=score_log_file_handle)

    # --- ステップ3: 最終構造選択と出力 (ログ出力変更済み) ---
    log("Step 3: Finalizing the best candidate structure...", "INFO", file_handle=score_log_file_handle)

    if best_structure is None:
        log("No suitable surrogate structure could be generated from templates or cluster building.", level="ERROR", file_handle=score_log_file_handle)
        if score_log_file_handle: score_log_file_handle.close() # ファイルを閉じる
        sys.exit(1)

    log(f"Best structure selected: '{best_name}' with score {best_score:.4f}", file_handle=score_log_file_handle)
    output_poscar_path = output_dir / f"best_surrogate_{best_name}.poscar"

    try:
        # 原子間距離の最終チェック
        all_dists = best_structure.get_all_distances(mic=True); symbols = best_structure.get_chemical_symbols(); too_close = False
        for i, j in combinations(range(len(best_structure)), 2):
            min_allowed_dist = (covalent_radii[atomic_numbers[symbols[i]]] + covalent_radii[atomic_numbers[symbols[j]]]) * 0.80
            if all_dists[i, j] < min_allowed_dist:
                warn_msg = f"Warning: Atoms {i}({symbols[i]})-{j}({symbols[j]}) are very close ({all_dists[i, j]:.3f} Å, threshold={min_allowed_dist:.3f}Å) in the final structure '{best_name}'. DFT relaxation might fail or require careful setup."
                log(warn_msg, level="WARN", file_handle=score_log_file_handle); too_close = True
        # POSCARファイル書き込み
        write(output_poscar_path, best_structure, format='vasp', vasp5=True, sort=True)
        log(f"Saved best surrogate structure to: {output_poscar_path}", file_handle=score_log_file_handle)
        print(f"\n>>>> Next Action: Please perform DFT relaxation (e.g., ISIF=2) on:\n{output_poscar_path.resolve()}\n")
        if score_log_file_handle: score_log_file_handle.write(f"\n>>>> Next Action: Please perform DFT relaxation (e.g., ISIF=2) on:\n{output_poscar_path.resolve()}\n")
        if too_close:
             warn_msg = ">>>> Warning: The generated structure contains atoms that are very close. Consider adjusting relaxation parameters (e.g., smaller POTIM) or manually inspecting the structure before running DFT.\n"
             print(warn_msg)
             if score_log_file_handle: score_log_file_handle.write(warn_msg)
    except Exception as e:
        log(f"Error saving POSCAR file: {e}", level="ERROR", file_handle=score_log_file_handle)

    # ファイルハンドルを閉じる (finallyブロックで確実に)
    finally:
        if score_log_file_handle:
            score_log_file_handle.close()
            log(f"Score log saved to {score_log_path}")

if __name__ == '__main__':
    main()