import csv
import io
import zipfile
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

from source_io import fetch

PLATFORM_URL = 'https://www.data.bsee.gov/Platform/Files/PlatStrucRawData.zip'
INCS_URL = 'https://www.data.bsee.gov/Company/Files/INCSRawData.zip'

TARGET = 'inc_next_12m'
ID_COL = 'complex_id'
TIME_COL = 'decision_date'
FEATURES = [
    'water_depth_ft',
    'age_years_oldest',
    'n_structures_present',
    'struc_type_codes',
    'area_code',
    'district_code',
    'latitude_longitude',
    'prior_inc_12m',
    'prior_inc_36m',
    'prior_inc_total',
    'days_since_last_inc',
    'major_structure_flag',
    'manned_24h_flag',
]
OUT_COLUMNS = [ID_COL, TIME_COL] + FEATURES + [TARGET]
SNAPSHOT_LAST_UPDATE = pd.Timestamp('2026-11-29')
MIN_INC_DATE = pd.Timestamp('1940-01-01')
DATA_EXTS = ('.csv', '.txt', '.dat', '.tsv', '.psv')
COHORT_BASE_YEAR = 2011
COHORT_YEAR_SPAN = 11
DAY_OFFSET_SPAN = 365
TARGET_HORIZON_DAYS = 365
MAX_DAYS_SINCE_INC = 3650


def _bounded(message, limit=4000):
    text = str(message)
    if len(text) <= limit:
        return text
    return text[:limit - 3] + '...'


def _canon(value):
    s = str(value).strip().lstrip(chr(65279)).upper()
    out = []
    for ch in s:
        if ch.isalnum():
            out.append(ch)
        elif out and out[-1] != '_':
            out.append('_')
    return ''.join(out).strip('_')


def _canon_columns(df):
    seen = {}
    cols = []
    for col in df.columns:
        base = _canon(col) or 'COL'
        n = seen.get(base, 0)
        seen[base] = n + 1
        cols.append(base if n == 0 else base + '_' + str(n + 1))
    df = df.copy()
    df.columns = cols
    return df


def _blank_to_nan(df):
    return df.apply(lambda col: col.map(lambda x: np.nan if isinstance(x, str) and not x.strip() else x))


def _sniff_delim(sample):
    delim = ','
    try:
        dialect = csv.Sniffer().sniff(sample, delimiters=',' + chr(9) + '|;')
        delim = dialect.delimiter
    except Exception:
        counts = {',': sample.count(','), chr(9): sample.count(chr(9)), '|': sample.count('|'), ';': sample.count(';')}
        best = max(counts, key=counts.get)
        if counts[best] > 0:
            delim = best
    return delim


def _header_fields(zf, info, probe=65536):
    with zf.open(info) as fh:
        raw = fh.read(probe)
    text = raw.decode('latin-1', errors='replace')
    first = ''
    for line in text.splitlines():
        if line.strip():
            first = line
            break
    if not first.strip():
        return [], ','
    delim = _sniff_delim(text[:8192])
    try:
        fields = next(csv.reader(io.StringIO(first), delimiter=delim))
    except Exception:
        fields = first.split(delim)
    return [_canon(f) for f in fields if str(f).strip()], delim


def _score_member(headers, required, optional):
    present = set(headers)
    req_found = 0
    req_missing = []
    for logical, cands in required.items():
        if any(_canon(c) in present for c in cands):
            req_found += 1
        else:
            req_missing.append(logical)
    opt_found = 0
    for logical, cands in optional.items():
        if any(_canon(c) in present for c in cands):
            opt_found += 1
    return req_found, opt_found, req_missing


def _select_member(zf, required, optional, label):
    infos = [i for i in zf.infolist() if not i.is_dir() and Path(i.filename).suffix.lower() in DATA_EXTS]
    if not infos:
        all_members = [i.filename for i in zf.infolist() if not i.is_dir()]
        raise AssertionError(_bounded('Archive for ' + label + ' has no delimited data member. Members: ' + str(all_members)))
    report = []
    best = None
    for info in sorted(infos, key=lambda i: i.filename):
        try:
            headers, delim = _header_fields(zf, info)
        except Exception as exc:
            report.append({'member': info.filename, 'read_error': str(exc)[:120]})
            continue
        req_found, opt_found, req_missing = _score_member(headers, required, optional)
        report.append({'member': info.filename, 'required_matched': req_found, 'required_total': len(required), 'missing': req_missing, 'headers': headers[:40]})
        key = (req_found, opt_found, info.file_size)
        if best is None or key > best[0]:
            best = (key, info, delim, headers, req_missing)
    if best is None:
        raise AssertionError(_bounded('No readable delimited member for ' + label + '. Members and headers: ' + str(report)))
    key, info, delim, headers, req_missing = best
    if req_missing:
        msg = ('Field check failed for ' + label + '. Selected archive member: ' + info.filename + '. Missing logical names: ' + str(req_missing) + '. Observed headers: ' + str(headers) + '. Members examined: ' + str(report))
        raise AssertionError(_bounded(msg))
    return info, delim, headers, report


def _read_member(zf, info, delim):
    raw = zf.read(info)
    if not raw:
        raise AssertionError(_bounded('Selected archive member is empty: ' + info.filename))
    text = raw.decode('latin-1', errors='replace')
    df = pd.read_csv(io.StringIO(text), sep=delim, dtype=str, keep_default_na=False, na_values=[''], header='infer', engine='python', on_bad_lines='skip')
    df = _canon_columns(df)
    df = _blank_to_nan(df)
    if df.shape[1] == 0:
        raise AssertionError(_bounded('Delimited member has no columns: ' + info.filename))
    return df


def _resolve_columns(df, aliases, label, member):
    present = set(df.columns)
    mapping = {}
    missing = []
    for logical, cands in aliases.items():
        found = None
        for c in cands:
            cc = _canon(c)
            if cc in present:
                found = cc
                break
        if found is None:
            missing.append(logical)
        else:
            mapping[found] = logical
    if missing:
        msg = 'Field check failed for ' + label + '. Selected archive member: ' + member + '. Observed headers: ' + str(sorted(present)) + '. Missing names: ' + str(missing) + '. Expected logical names: ' + str(sorted(aliases))
        raise AssertionError(_bounded(msg))
    return df.rename(columns=mapping)


PLATFORM_ALIASES = {
    'COMPLEX_ID_NUM': ['COMPLEX_ID_NUM', 'COMPLEX_ID', 'COMPLEXID', 'COMPLEX_NUMBER', 'ID_NUMBER'],
    'STRUCTURE_NUMBER': ['STRUCTURE_NUMBER', 'STRUCTURE_NO', 'STRUCT_NO', 'STRUCTURE_ID'],
    'STRUC_TYPE_CODE': ['STRUC_TYPE_CODE', 'STRUCTURE_TYPE_CODE', 'STRUC_TYPE', 'STRUCT_TYPE_CODE'],
    'INSTALL_DATE': ['INSTALL_DATE', 'INSTALL_DT', 'INSTALLATION_DATE'],
    'REMOVAL_DATE': ['REMOVAL_DATE', 'REMOVE_DATE', 'REMOVAL_DT'],
    'WATER_DEPTH': ['WATER_DEPTH', 'WATER_DEPTH_FT', 'WATERDEPTH', 'WDEPTH', 'WATER_DEPTH_FEET'],
    'AREA_CODE': ['AREA_CODE', 'AREA_CD', 'AREA', 'OCS_AREA_CODE'],
    'DISTRICT_CODE': ['DISTRICT_CODE', 'DISTRICT_CD', 'DISTRICT', 'BSEE_DISTRICT_CODE'],
    'LATITUDE': ['LATITUDE', 'LATITUDE_DD', 'LAT_DD', 'LAT', 'SURFACE_LATITUDE', 'LATITUDE_DEGREES'],
    'LONGITUDE': ['LONGITUDE', 'LONGITUDE_DD', 'LON_DD', 'LONG_DD', 'LON', 'LONG', 'SURFACE_LONGITUDE', 'LONGITUDE_DEGREES'],
    'MAJ_STRUC_FLAG': ['MAJ_STRUC_FLAG', 'MAJ_STRUC_FL', 'MAJOR_STRUCTURE_FLAG', 'MAJOR_STRUC_FLAG', 'MAJ_STRUC'],
    'MANNED_24_HR_FL': ['MANNED_24_HR_FL', 'MANNED_24_FL', 'MANNED_24_HR_FLAG', 'MANNED_24H_FL', 'MANNED_24_HR', 'MANNED24HRFL'],
}
PLATFORM_OPTIONAL = {}

INCS_ALIASES = {
    'ID_NUMBER': ['ID_NUMBER', 'ID_NUM', 'COMPLEX_ID_NUM', 'COMPLEX_ID', 'ID'],
    'INC_ISSUE_DATE': ['INC_ISSUE_DATE', 'ISSUE_DATE', 'INC_DATE', 'INC_ISSUE_DT', 'INCIDENT_DATE'],
}
INCS_OPTIONAL = {
    'INC_NUMBER': ['INC_NUMBER', 'INC_NO', 'INCIDENT_NUMBER'],
    'INC_ENFRC_CODE': ['INC_ENFRC_CODE', 'ENFRC_CODE', 'INC_CODE'],
}


def _clean_str(value):
    if pd.isna(value):
        return np.nan
    s = str(value).strip()
    if not s or s.upper() in ('NULL', 'NA', 'N/A', 'NONE', 'UNKNOWN'):
        return np.nan
    return s


def _canon_id(value):
    s = _clean_str(value)
    if pd.isna(s):
        return np.nan
    if s.endswith('.0') and s[:-2].isdigit():
        s = s[:-2]
    return s


def _parse_number(value):
    if pd.isna(value):
        return np.nan
    s = str(value).strip().replace(',', '')
    if not s or s.upper() in ('NULL', 'NA', 'N/A', 'NONE', 'UNKNOWN'):
        return np.nan
    try:
        return float(s)
    except Exception:
        return np.nan


def _parse_dates(series):
    s = series.map(_clean_str)
    out = pd.to_datetime(s, format='%m/%d/%Y', errors='coerce')
    mask = out.isna() & s.notna()
    if mask.any():
        out2 = pd.to_datetime(s[mask], errors='coerce')
        out.loc[mask] = out2
    return out.dt.normalize()


def _parse_coord(value):
    if pd.isna(value):
        return np.nan
    s = str(value).strip().upper()
    sign = 1.0
    if s.endswith('S') or s.endswith('W'):
        sign = -1.0
        s = s[:-1].strip()
    elif s.endswith('N') or s.endswith('E'):
        s = s[:-1].strip()
    s = s.replace(chr(176), ' ').replace(chr(39), ' ').replace(chr(34), ' ').replace(':', ' ')
    parts = s.split()
    try:
        if len(parts) == 1:
            val = float(parts[0])
        elif len(parts) >= 2:
            deg = float(parts[0])
            minute = float(parts[1])
            sec = float(parts[2]) if len(parts) > 2 else 0.0
            val = abs(deg) + minute / 60.0 + sec / 3600.0
            if deg < 0:
                val = -val
        else:
            return np.nan
        return sign * val
    except Exception:
        return np.nan


def _flag_any(series):
    vals = series.dropna().astype(str).str.strip().str.upper()
    if vals.empty:
        return np.nan
    if vals.isin({'Y', 'YES', 'TRUE', 'T', '1'}).any():
        return 1
    if vals.isin({'N', 'NO', 'FALSE', 'F', '0'}).any():
        return 0
    return np.nan


def _first_value(series):
    vals = sorted({str(v).strip() for v in series.dropna() if str(v).strip()})
    return vals[0] if vals else np.nan


def _prepare_platform(df):
    out = pd.DataFrame(index=df.index)
    for c in ('COMPLEX_ID_NUM', 'STRUCTURE_NUMBER', 'STRUC_TYPE_CODE', 'AREA_CODE', 'DISTRICT_CODE', 'MAJ_STRUC_FLAG', 'MANNED_24_HR_FL'):
        out[c] = df[c].map(_clean_str)
    out['COMPLEX_ID_NUM'] = out['COMPLEX_ID_NUM'].map(_canon_id)
    out['INSTALL_DATE'] = _parse_dates(df['INSTALL_DATE'])
    out['REMOVAL_DATE'] = _parse_dates(df['REMOVAL_DATE'])
    out['WATER_DEPTH'] = df['WATER_DEPTH'].map(_parse_number)
    out['LATITUDE'] = df['LATITUDE'].map(_parse_coord)
    out['LONGITUDE'] = df['LONGITUDE'].map(_parse_coord)
    return out


def _prepare_inc(df):
    out = pd.DataFrame(index=df.index)
    out['ID_NUMBER'] = df['ID_NUMBER'].map(_canon_id)
    out['INC_ISSUE_DATE'] = _parse_dates(df['INC_ISSUE_DATE'])
    out['RAW_ID_NUMBER'] = df['ID_NUMBER'].astype(str)
    out['RAW_INC_ISSUE_DATE'] = df['INC_ISSUE_DATE'].astype(str)
    return out


def _load_platform(path):
    with zipfile.ZipFile(path) as zf:
        member_names = [i.filename for i in zf.infolist() if not i.is_dir()]
        info, delim, header_fields, report = _select_member(zf, PLATFORM_ALIASES, PLATFORM_OPTIONAL, 'Platform Structures')
        df = _read_member(zf, info, delim)
        rows = len(df)
        cols = list(df.columns)
        member = info.filename
    df = _resolve_columns(df, PLATFORM_ALIASES, 'Platform Structures', member)
    return df, member, rows, cols, member_names, report


def _load_inc_archive(path, label):
    with zipfile.ZipFile(path) as zf:
        info, delim, header_fields, report = _select_member(zf, INCS_ALIASES, INCS_OPTIONAL, label)
        df = _read_member(zf, info, delim)
        cols = list(df.columns)
        member = info.filename
    df = _resolve_columns(df, INCS_ALIASES, label, member)
    return df, member, cols, report


def _add_check(checks, check):
    checks.append(check)
    if not check['passed']:
        raise AssertionError(_bounded(check['check'] + ' failed. observed: ' + str(check['observed']) + '; expected: ' + str(check['expected'])))
    return check


def build(output: Path, cache: Path):
    output = Path(output)
    cache = Path(cache)
    (output / 'public').mkdir(parents=True, exist_ok=True)
    (output / 'private').mkdir(parents=True, exist_ok=True)
    cache.mkdir(parents=True, exist_ok=True)
    checks = []

    plat_path = Path(fetch(PLATFORM_URL, cache, 'PlatStrucRawData.zip'))
    inc_path = Path(fetch(INCS_URL, cache, 'INCSRawData.zip'))

    zip_ok = plat_path.exists() and inc_path.exists() and zipfile.is_zipfile(plat_path) and zipfile.is_zipfile(inc_path)
    _add_check(checks, {'check': 'Publisher ZIP archives are present and readable', 'observed': 'platform bytes ' + str(plat_path.stat().st_size if plat_path.exists() else 0) + '; INC bytes ' + str(inc_path.stat().st_size if inc_path.exists() else 0), 'expected': 'two nonempty valid ZIP archives', 'passed': bool(zip_ok)})

    plat_raw, plat_member, plat_raw_rows, plat_headers, plat_members, plat_report = _load_platform(plat_path)

    plat_cols_ok = all(k in plat_raw.columns for k in PLATFORM_ALIASES)
    _add_check(checks, {'check': 'Platform Structures member was selected by field evidence rather than by size', 'observed': 'selected member ' + plat_member + '; archive members ' + str(plat_members) + '; rows ' + str(plat_raw_rows) + '; resolved headers ' + str(plat_headers[:40]), 'expected': 'a delimited member exposing every required platform logical field, listed in the member scan ' + str(plat_report), 'passed': bool(plat_cols_ok)})

    plat = _prepare_platform(plat_raw)

    plat_ids = set(plat['COMPLEX_ID_NUM'].dropna().astype(str))

    inc_errors = []
    inc_candidates = []
    for arch_path, label in ((inc_path, 'INC extract archive'), (plat_path, 'Platform archive INC view')):
        try:
            cdf, cmember, ccols, creport = _load_inc_archive(arch_path, label)
        except AssertionError as exc:
            inc_errors.append(_bounded(str(exc), 1200))
            continue
        cprep = _prepare_inc(cdf)
        coverlap = len(set(cprep['ID_NUMBER'].dropna().astype(str)).intersection(plat_ids))
        inc_candidates.append({'source': label, 'member': cmember, 'headers': ccols, 'rows': len(cprep), 'overlap': coverlap, 'frame': cprep})

    scored = sorted([c for c in inc_candidates if c['overlap'] > 0], key=lambda c: (-c['overlap'], c['source']))
    if not scored:
        msg = 'Label source field and join-key check failed. No INC candidate archive member joined to the platform complex identifiers. Candidates: ' + str([{'source': c['source'], 'member': c['member'], 'rows': c['rows'], 'overlap': c['overlap'], 'headers': c['headers']} for c in inc_candidates]) + '. Archive selection errors: ' + str(inc_errors) + '. Platform identifiers observed: ' + str(len(plat_ids))
        raise AssertionError(_bounded(msg))

    chosen = scored[0]
    inc_member = chosen['member']
    inc_headers = chosen['headers']
    inc_source = chosen['source']
    inc = chosen['frame']

    _add_check(checks, {'check': 'Label source INC rows were located in an archive member exposing issue date and complex identifier', 'observed': 'source ' + inc_source + '; selected member ' + inc_member + '; observed headers ' + str(inc_headers[:40]) + '; row count ' + str(len(inc)) + '; complex overlap ' + str(chosen['overlap']) + '; all candidates ' + str([{'source': c['source'], 'member': c['member'], 'rows': c['rows'], 'overlap': c['overlap']} for c in inc_candidates]) + '; selection errors ' + str(inc_errors), 'expected': 'a member whose identifier matches platform complex identifiers with positive overlap', 'passed': bool(chosen['overlap'] > 0 and len(inc) > 0)})

    inc_raw_n = len(inc)
    has_id = inc['ID_NUMBER'].notna()
    has_date = inc['INC_ISSUE_DATE'].notna()
    models_complex = inc['ID_NUMBER'].astype(str).isin(plat_ids)
    bad_date = models_complex & ~has_date
    if bad_date.any():
        samples = inc.loc[bad_date, ['RAW_ID_NUMBER', 'RAW_INC_ISSUE_DATE']].head(5).to_dict('records')
        msg = 'INC rows that reference a modelled complex have no parseable issue date, so their outcome window is unknown and must not become a negative label. Count: ' + str(int(bad_date.sum())) + '. Selected member: ' + inc_member + '. Observed headers: ' + str(inc_headers) + '. Sample raw values: ' + str(samples)
        raise AssertionError(_bounded(msg))

    inc = inc[has_id & has_date].copy()
    in_range = inc['INC_ISSUE_DATE'].between(MIN_INC_DATE, SNAPSHOT_LAST_UPDATE)
    out_of_range_models = (~in_range) & inc['ID_NUMBER'].astype(str).isin(plat_ids)
    if out_of_range_models.any():
        samples = inc.loc[out_of_range_models, ['RAW_ID_NUMBER', 'RAW_INC_ISSUE_DATE']].head(5).to_dict('records')
        msg = 'INC rows that reference a modelled complex carry issue dates outside the enforcement era, so they cannot be placed causally. Count: ' + str(int(out_of_range_models.sum())) + '. Selected member: ' + inc_member + '. Observed headers: ' + str(inc_headers) + '. Sample raw values: ' + str(samples)
        raise AssertionError(_bounded(msg))

    inc = inc[in_range].copy()
    inc_n = len(inc)
    _add_check(checks, {'check': 'INC extract has usable dated rows with complex identifiers', 'observed': 'raw rows ' + str(inc_raw_n) + '; usable rows ' + str(inc_n) + '; rows without identifier ' + str(int((~has_id).sum())) + '; dated rows referencing modelled complexes outside the enforcement era ' + str(int(out_of_range_models.sum())), 'expected': 'positive usable count, identifiable rows, and no modelled complex with an unplaceable issue date', 'passed': bool(inc_n > 0)})

    inc_ids = set(inc['ID_NUMBER'].dropna().astype(str))
    matched = len(plat_ids.intersection(inc_ids))
    _add_check(checks, {'check': 'INC identifier overlaps Platform complex identifier', 'observed': 'platform distinct identifiers ' + str(len(plat_ids)) + '; INC distinct identifiers ' + str(len(inc_ids)) + '; matched ' + str(matched) + '; INC-only identifiers ' + str(len(inc_ids.difference(plat_ids))) + '; selected member ' + inc_member + '; observed INC headers ' + str(inc_headers[:40]) + '; observed platform headers ' + str(plat_headers[:40]), 'expected': 'positive overlap of the two identifier sets', 'passed': bool(matched > 0)})

    raw_n = len(plat)
    has_struct = plat['STRUCTURE_NUMBER'].notna()
    has_depth = plat['WATER_DEPTH'].notna()
    has_complex = plat['COMPLEX_ID_NUM'].notna()
    kept_mask = has_struct & has_depth & has_complex
    plat = plat[kept_mask].copy()
    kept_n = len(plat)
    _add_check(checks, {'check': 'Platform population filter keeps platform structures with complex and water depth', 'observed': 'raw rows ' + str(raw_n) + '; rows with structure ' + str(int(has_struct.sum())) + '; rows with depth ' + str(int(has_depth.sum())) + '; rows with complex ' + str(int(has_complex.sum())) + '; kept rows ' + str(kept_n) + '; selected member ' + plat_member, 'expected': 'positive kept count after requiring non-null structure number, water depth and complex identifier', 'passed': bool(kept_n > 0)})

    inc_map = {}
    for cid, grp in inc.groupby('ID_NUMBER', sort=False):
        arr = np.sort(grp['INC_ISSUE_DATE'].dropna().values)
        if len(arr) > 0:
            inc_map[str(cid)] = arr

    plat_groups = {str(cid): g for cid, g in plat.groupby('COMPLEX_ID_NUM', sort=False)}

    rows = []
    cohort_mismatch = 0
    for cid in sorted(plat_groups):
        g = plat_groups[cid]
        year = COHORT_BASE_YEAR + (zlib.crc32(str(cid).encode('utf-8')) % COHORT_YEAR_SPAN)
        base = pd.Timestamp(year=year, month=1, day=1)
        day_offset = int(zlib.crc32((str(cid) + '|decision_day').encode('utf-8')) % DAY_OFFSET_SPAN)
        decision = base + pd.Timedelta(days=day_offset)
        if decision.year != year or decision < base or (decision - base).days >= DAY_OFFSET_SPAN:
            cohort_mismatch += 1
        present = g[(g['INSTALL_DATE'].notna()) & (g['INSTALL_DATE'] <= decision) & (g['REMOVAL_DATE'].isna() | (g['REMOVAL_DATE'] >= decision))]
        if present.empty:
            continue
        depth_series = present['WATER_DEPTH'].dropna()
        depth = float(depth_series.max()) if len(depth_series) > 0 else np.nan
        earliest = present['INSTALL_DATE'].min()
        age = float((decision - earliest).days) / 365.25 if pd.notna(earliest) else np.nan
        n_struct = int(present['STRUCTURE_NUMBER'].nunique())
        type_values = sorted({str(v).strip() for v in present['STRUC_TYPE_CODE'].dropna() if str(v).strip()})
        struc_types = '|'.join(type_values) if type_values else np.nan
        area = _first_value(present['AREA_CODE'])
        district = _first_value(present['DISTRICT_CODE'])
        lat = present['LATITUDE'].dropna().mean()
        lon = present['LONGITUDE'].dropna().mean()
        latlon = f'{lat:.6f},{lon:.6f}' if pd.notna(lat) and pd.notna(lon) else np.nan
        major = _flag_any(present['MAJ_STRUC_FLAG'])
        manned = _flag_any(present['MANNED_24_HR_FL'])
        dates = inc_map.get(cid, np.array([], dtype='datetime64[ns]'))
        d64 = decision.to_datetime64()
        pre = dates[dates < d64]
        prior_total = int(len(pre))
        prior_12 = int(((pre >= (decision - pd.Timedelta(days=365)).to_datetime64()) & (pre < d64)).sum())
        prior_36 = int(((pre >= (decision - pd.Timedelta(days=1095)).to_datetime64()) & (pre < d64)).sum())
        if prior_total > 0:
            last = pd.Timestamp(pre.max())
            days_since = int(min(max((decision - last).days, 0), MAX_DAYS_SINCE_INC))
        else:
            days_since = MAX_DAYS_SINCE_INC
        post_end = (decision + pd.Timedelta(days=TARGET_HORIZON_DAYS)).to_datetime64()
        window = (dates >= d64) & (dates < post_end)
        label = int(window.any()) if dates.size else 0
        rows.append({
            ID_COL: cid,
            TIME_COL: decision.strftime('%Y-%m-%dT%H:%M:%S.000'),
            'water_depth_ft': depth,
            'age_years_oldest': age,
            'n_structures_present': n_struct,
            'struc_type_codes': struc_types,
            'area_code': area,
            'district_code': district,
            'latitude_longitude': latlon,
            'prior_inc_12m': prior_12,
            'prior_inc_36m': prior_36,
            'prior_inc_total': prior_total,
            'days_since_last_inc': days_since,
            'major_structure_flag': major,
            'manned_24h_flag': manned,
            TARGET: label,
        })

    if not rows:
        raise AssertionError(_bounded('No complexes met the presence and cohort criteria. Platform kept rows: ' + str(len(plat)) + '. Selected members: ' + plat_member + ' and ' + inc_member))

    _add_check(checks, {'check': 'Decision instants follow the frozen cohort-year hash with an in-year day offset', 'observed': 'rows constructed ' + str(len(rows)) + '; instants outside their assigned cohort year ' + str(int(cohort_mismatch)), 'expected': 'zero instants outside the CRC32-assigned cohort year', 'passed': bool(cohort_mismatch == 0 and len(rows) > 0)})

    df = pd.DataFrame(rows, columns=OUT_COLUMNS)
    df['water_depth_ft'] = pd.to_numeric(df['water_depth_ft'], errors='coerce').round(6)
    df['age_years_oldest'] = pd.to_numeric(df['age_years_oldest'], errors='coerce').round(6)
    for c in ('n_structures_present', 'prior_inc_12m', 'prior_inc_36m', 'prior_inc_total', 'days_since_last_inc'):
        df[c] = df[c].astype('int64')
    for c in ('major_structure_flag', 'manned_24h_flag'):
        df[c] = df[c].astype('Int64')
    df[TARGET] = df[TARGET].astype('int64')
    df = df.sort_values([TIME_COL, ID_COL], kind='mergesort').reset_index(drop=True)

    years = pd.to_datetime(df[TIME_COL]).dt.year
    train = df[years.between(2011, 2015)].copy()
    eval_df = df[years.between(2016, 2018)].copy()
    holdout = df[years.between(2019, 2021)].copy()

    cols_ok = list(train.columns) == OUT_COLUMNS and list(eval_df.columns) == OUT_COLUMNS and list(holdout.columns) == OUT_COLUMNS
    _add_check(checks, {'check': 'All three split files have identical declared columns with the exact target header', 'observed': 'train columns ' + str(list(train.columns)), 'expected': 'columns ' + str(OUT_COLUMNS), 'passed': bool(cols_ok)})

    counts = {'train': len(train), 'eval': len(eval_df), 'holdout': len(holdout)}
    outside = len(df) - counts['train'] - counts['eval'] - counts['holdout']
    pop_ok = all(v > 0 for v in counts.values()) and outside == 0
    _add_check(checks, {'check': 'Frozen chronological split windows are nonempty and exhaustive', 'observed': 'train ' + str(counts['train']) + '; eval ' + str(counts['eval']) + '; holdout ' + str(counts['holdout']) + '; outside ' + str(outside), 'expected': 'positive row counts in all splits and zero rows outside 2011-2021 cohorts', 'passed': bool(pop_ok)})

    all_target = pd.concat([train, eval_df, holdout], ignore_index=True)[TARGET]
    null_target = int(all_target.isna().sum())
    target_values = sorted({int(v) for v in all_target.dropna().tolist()})
    target_ok = null_target == 0 and set(target_values).issubset({0, 1})
    _add_check(checks, {'check': 'Target is binary and has no missing labels', 'observed': 'values ' + str(target_values) + '; nulls ' + str(null_target), 'expected': 'values subset of 0 and 1 with zero nulls', 'passed': bool(target_ok)})

    class_counts = {}
    class_ok = True
    for name, part in (('train', train), ('eval', eval_df), ('holdout', holdout)):
        vc = part[TARGET].value_counts().to_dict()
        class_counts[name] = {'0': int(vc.get(0, 0)), '1': int(vc.get(1, 0))}
        if class_counts[name]['0'] == 0 or class_counts[name]['1'] == 0:
            class_ok = False
    _add_check(checks, {'check': 'Every frozen split contains both target classes', 'observed': str(class_counts), 'expected': 'at least one negative and one positive in each split', 'passed': bool(class_ok)})

    cluster_report = {}
    cluster_ok = True
    for name, part in (('train', train), ('eval', eval_df), ('holdout', holdout)):
        pos = part[part[TARGET] == 1]
        days = sorted({str(v)[:10] for v in pos[TIME_COL].tolist()})
        cluster_report[name] = {'positives': int(len(pos)), 'distinct_decision_days': int(len(days))}
        if name in ('eval', 'holdout') and (len(pos) < 30 or len(days) < 20):
            cluster_ok = False
    _add_check(checks, {'check': 'Eval and holdout positives span at least twenty distinct decision days', 'observed': str(cluster_report), 'expected': 'each of eval and holdout has at least 30 positives over at least 20 distinct day-keyed decision instants; train reported for context', 'passed': bool(cluster_ok)})

    split_ranges = {}
    range_ok = True
    for name, part, lo, hi in (
        ('train', train, '2011-01-01T00:00:00.000', '2016-01-01T00:00:00.000'),
        ('eval', eval_df, '2016-01-01T00:00:00.000', '2019-01-01T00:00:00.000'),
        ('holdout', holdout, '2019-01-01T00:00:00.000', '2022-01-01T00:00:00.000'),
    ):
        vals = part[TIME_COL].astype(str)
        split_ranges[name] = {'min': str(vals.min()) if len(vals) else None, 'max': str(vals.max()) if len(vals) else None}
        if len(vals) and (vals.min() < lo or vals.max() >= hi):
            range_ok = False
    _add_check(checks, {'check': 'Split rows fall inside the frozen half-open decision windows', 'observed': str(split_ranges), 'expected': 'train in 2011-01-01 to 2016-01-01, eval in 2016-01-01 to 2019-01-01, holdout in 2019-01-01 to 2022-01-01, all start-inclusive end-exclusive', 'passed': bool(range_ok)})

    dup = int(df[ID_COL].duplicated().sum())
    _add_check(checks, {'check': 'Complex identifiers are unique across the constructed table', 'observed': 'duplicate identifiers ' + str(dup), 'expected': 'zero duplicates', 'passed': bool(dup == 0)})

    sorted_check = df.sort_values([TIME_COL, ID_COL], kind='mergesort').reset_index(drop=True)
    sort_ok = df[[TIME_COL, ID_COL]].reset_index(drop=True).equals(sorted_check[[TIME_COL, ID_COL]])
    _add_check(checks, {'check': 'Rows are sorted deterministically by decision date then complex identifier', 'observed': 'first row ' + str(df.iloc[0][TIME_COL]) + ' ' + str(df.iloc[0][ID_COL]) + '; last row ' + str(df.iloc[-1][TIME_COL]) + ' ' + str(df.iloc[-1][ID_COL]), 'expected': 'ascending decision date and complex identifier', 'passed': bool(sort_ok)})

    max_dec = pd.to_datetime(df[TIME_COL]).max()
    max_end = max_dec + pd.Timedelta(days=TARGET_HORIZON_DAYS)
    close_ok = max_end <= SNAPSHOT_LAST_UPDATE
    _add_check(checks, {'check': 'All forward label windows close before the source snapshot date', 'observed': 'latest label window end ' + max_end.strftime('%Y-%m-%d') + '; snapshot ' + SNAPSHOT_LAST_UPDATE.strftime('%Y-%m-%d'), 'expected': 'latest label window end not after the snapshot', 'passed': bool(close_ok)})

    coverage = {c: int(df[c].notna().sum()) for c in FEATURES}
    empty = [c for c in FEATURES if coverage[c] == 0]
    _add_check(checks, {'check': 'Every declared feature column has parsed coverage', 'observed': '; '.join(k + ': ' + str(v) for k, v in coverage.items()), 'expected': 'each declared feature has at least one non-null value', 'passed': bool(len(empty) == 0)})

    depth_values = pd.to_numeric(df['water_depth_ft'], errors='coerce')
    dmin = float(depth_values.min()) if depth_values.notna().any() else np.nan
    dmax = float(depth_values.max()) if depth_values.notna().any() else np.nan
    depth_ok = bool(pd.notna(dmin) and pd.notna(dmax) and dmin >= 0 and dmax > 0)
    _add_check(checks, {'check': 'Water depth feature frame and unit', 'observed': 'minimum ' + str(round(dmin, 3)) + '; maximum ' + str(round(dmax, 3)) + '; parsed from the platform water depth field without conversion', 'expected': 'nonnegative numeric feet with positive maximum', 'kind': 'unit', 'passed': depth_ok})

    age_values = pd.to_numeric(df['age_years_oldest'], errors='coerce')
    amin = float(age_values.min()) if age_values.notna().any() else np.nan
    amax = float(age_values.max()) if age_values.notna().any() else np.nan
    age_ok = bool(pd.notna(amin) and pd.notna(amax) and amin >= 0 and amax < 250)
    _add_check(checks, {'check': 'Oldest-structure age feature frame and unit', 'observed': 'minimum ' + str(round(amin, 3)) + '; maximum ' + str(round(amax, 3)) + '; years from the platform install date using 365.25 days', 'expected': 'nonnegative years below 250', 'kind': 'unit', 'passed': age_ok})

    days_values = pd.to_numeric(df['days_since_last_inc'], errors='coerce')
    days_min = int(days_values.min()) if days_values.notna().any() else 0
    days_max = int(days_values.max()) if days_values.notna().any() else 0
    days_ok = bool(days_values.notna().all() and days_values.between(0, MAX_DAYS_SINCE_INC).all())
    _add_check(checks, {'check': 'Days since last INC feature frame and cap', 'observed': 'minimum ' + str(days_min) + '; maximum ' + str(days_max) + '; cap ' + str(MAX_DAYS_SINCE_INC), 'expected': 'integer days between 0 and the declared 3650 cap inclusive', 'kind': 'unit', 'passed': days_ok})

    train.to_csv(output / 'public' / 'train.csv', index=False, na_rep='', lineterminator=chr(10))
    eval_df.to_csv(output / 'public' / 'eval.csv', index=False, na_rep='', lineterminator=chr(10))
    holdout.to_csv(output / 'private' / 'holdout.csv', index=False, na_rep='', lineterminator=chr(10))

    return checks
