"""Match Energy Performance Certificates to Price Paid sales.

1. Property level, within the same postcode. Both addresses are split into tokens. The number
   tokens (house and flat numbers such as 10, 12, 40A) must be the same set on both sides; the
   word tokens must overlap (overlap coefficient). Addresses without numbers need a higher word
   overlap. Certificates are grouped into properties by UPRN, or by postcode, numbers and words
   when the UPRN is missing.
2. A sale address that fits two properties equally well is left unmatched (ambiguous).
3. Sale level: the latest certificate for the matched property lodged on or before the sale
   date. A certificate lodged after the sale did not exist when the property was sold.

Only aggregate match statistics are written to outputs/. Addresses stay in the warehouse.
"""

from __future__ import annotations

import duckdb
import pandas as pd

from property_price.config import Settings
from property_price.epc import paths as epc_paths

MIN_OVERLAP_WITH_NUMBERS = 0.5
MIN_OVERLAP_WITHOUT_NUMBERS = 0.8
STOPWORDS = ["FLAT", "APARTMENT", "APT", "UNIT", "THE", "AND", "OF"]

MACROS = f"""
CREATE OR REPLACE TEMP MACRO addr_tokens(s) AS list_filter(
    string_split_regex(trim(regexp_replace(upper(coalesce(s, '')), '[^A-Z0-9]+', ' ', 'g')),
                       '\\s+'), lambda x: x <> '');
CREATE OR REPLACE TEMP MACRO num_key(t) AS array_to_string(
    list_sort(list_distinct(list_filter(t, lambda x: regexp_matches(x, '[0-9]')))), ' ');
CREATE OR REPLACE TEMP MACRO word_set(t) AS list_sort(list_distinct(list_filter(t,
    lambda x: NOT regexp_matches(x, '[0-9]') AND NOT list_contains({STOPWORDS!r}, x))));
CREATE OR REPLACE TEMP MACRO overlap(a, b) AS
    len(list_intersect(a, b)) / greatest(least(len(a), len(b)), 1);
"""

EPC_ATTRIBUTES = """
    TRY_CAST(c.total_floor_area AS DOUBLE) AS epc_floor_area,
    TRY_CAST(c.number_habitable_rooms AS DOUBLE) AS epc_rooms,
    c.construction_age_band AS epc_age_band,
    c.built_form AS epc_built_form,
    c.property_type AS epc_property_type,
    c.current_energy_rating AS epc_energy_rating,
    c.floor_level AS epc_floor_level,
    c.lodgement_date AS epc_lodgement_date"""


def run(settings: Settings) -> dict[str, pd.DataFrame]:
    table = epc_paths(settings)["table"].as_posix()
    con = duckdb.connect(str(settings.warehouse))
    try:
        con.execute(MACROS)
        # Sale-side properties.
        con.execute("""CREATE OR REPLACE TEMP TABLE pp AS
            SELECT postcode, saon, paon, street, md5(concat_ws('|', postcode, saon, paon, street))
                   AS pp_id,
                   addr_tokens(concat_ws(' ', saon, paon, street)) AS t
            FROM (SELECT DISTINCT postcode, saon, paon, street FROM sale_addresses)""")
        con.execute("""CREATE OR REPLACE TEMP TABLE pp_k AS
            SELECT pp_id, postcode, num_key(t) AS nums, word_set(t) AS words FROM pp""")
        # Certificate-side properties and address forms.
        con.execute(f"""CREATE OR REPLACE TEMP TABLE ec AS
            SELECT certificate_number, upper(trim(postcode)) AS postcode, nullif(trim(uprn), '')
                   AS uprn, addr_tokens(concat_ws(' ', address1, address2, address3)) AS t,
                   TRY_CAST(lodgement_date AS DATE) AS lodged
            FROM read_parquet('{table}')""")
        con.execute("""CREATE OR REPLACE TEMP TABLE ec_k AS
            SELECT *, coalesce('U' || uprn, md5(concat_ws('|', postcode, nums,
                   array_to_string(words, ' ')))) AS epc_id
            FROM (SELECT certificate_number, postcode, uprn, lodged, num_key(t) AS nums,
                         word_set(t) AS words FROM ec)""")
        con.execute("""CREATE OR REPLACE TEMP TABLE ec_forms AS
            SELECT DISTINCT postcode, nums, words, epc_id FROM ec_k""")
        # Candidate pairs, scores, best property per sale address.
        con.execute(f"""CREATE OR REPLACE TEMP TABLE scored AS
            SELECT p.pp_id, e.epc_id, max(overlap(p.words, e.words)) AS score, p.nums
            FROM pp_k p JOIN ec_forms e ON p.postcode = e.postcode AND p.nums = e.nums
            GROUP BY p.pp_id, e.epc_id, p.nums
            HAVING max(overlap(p.words, e.words)) >= CASE WHEN p.nums = ''
                   THEN {MIN_OVERLAP_WITHOUT_NUMBERS} ELSE {MIN_OVERLAP_WITH_NUMBERS} END""")
        con.execute("""CREATE OR REPLACE TABLE property_match AS
            SELECT pp_id, any_value(epc_id) AS epc_id, max(score) AS score,
                   count(*) AS tied
            FROM (SELECT *, rank() OVER (PARTITION BY pp_id ORDER BY score DESC) AS r FROM scored)
            WHERE r = 1 GROUP BY pp_id""")
        # Sale level: latest certificate on or before the sale date.
        con.execute(f"""CREATE OR REPLACE TABLE sale_epc AS
            WITH s AS (
                SELECT s.transaction_id, s.sale_date, s.property_type, m.epc_id, m.tied
                FROM sales s
                JOIN sale_addresses a USING (transaction_id)
                LEFT JOIN pp ON pp.postcode = a.postcode AND pp.saon IS NOT DISTINCT FROM a.saon
                     AND pp.paon IS NOT DISTINCT FROM a.paon
                     AND pp.street IS NOT DISTINCT FROM a.street
                LEFT JOIN property_match m ON m.pp_id = pp.pp_id
            ),
            prior AS (
                SELECT s.transaction_id, k.certificate_number,
                       row_number() OVER (PARTITION BY s.transaction_id
                                          ORDER BY k.lodged DESC, k.certificate_number DESC) AS rn
                FROM s JOIN ec_k k ON k.epc_id = s.epc_id AND k.lodged <= s.sale_date
                WHERE s.tied = 1
            )
            SELECT s.transaction_id,
                   CASE WHEN s.epc_id IS NULL THEN 'no matching property'
                        WHEN s.tied > 1 THEN 'ambiguous'
                        WHEN p.certificate_number IS NULL THEN 'no certificate before sale'
                        ELSE 'matched' END AS match_status,
                   {EPC_ATTRIBUTES}
            FROM s
            LEFT JOIN prior p ON p.transaction_id = s.transaction_id AND p.rn = 1
            LEFT JOIN read_parquet('{table}') c ON c.certificate_number = p.certificate_number""")
        summary = con.execute("""SELECT year(s.sale_date) AS year, count(*) AS sales,
                round(100 * avg(CASE WHEN e.match_status <> 'no matching property'
                                THEN 1 ELSE 0 END), 1) AS property_found_pct,
                round(100 * avg(CASE WHEN e.match_status = 'ambiguous' THEN 1 ELSE 0 END), 2)
                    AS ambiguous_pct,
                round(100 * avg(CASE WHEN e.match_status = 'matched' THEN 1 ELSE 0 END), 1)
                    AS certificate_before_sale_pct
            FROM sales s JOIN sale_epc e USING (transaction_id) GROUP BY 1 ORDER BY 1""").df()
        agreement = con.execute("""SELECT s.property_type,
                count(*) AS matched_sales,
                round(100 * avg(CASE
                    WHEN s.property_type = 'F' THEN e.epc_property_type IN ('Flat', 'Maisonette')
                    ELSE e.epc_property_type IN ('House', 'Bungalow', 'Park home') END::INT), 1)
                    AS type_agrees_pct,
                round(100 * avg(CASE
                    WHEN s.property_type = 'D' THEN e.epc_built_form = 'Detached'
                    WHEN s.property_type = 'S' THEN e.epc_built_form = 'Semi-Detached'
                    WHEN s.property_type = 'T' THEN e.epc_built_form IN ('Mid-Terrace',
                         'End-Terrace', 'Enclosed Mid-Terrace', 'Enclosed End-Terrace')
                    ELSE NULL END::INT), 1) AS built_form_agrees_pct,
                round(median(e.epc_floor_area), 1) AS median_floor_area
            FROM sales s JOIN sale_epc e USING (transaction_id)
            WHERE e.match_status = 'matched' GROUP BY 1 ORDER BY 1""").df()
    finally:
        con.close()
    settings.outputs.mkdir(parents=True, exist_ok=True)
    summary.to_csv(settings.outputs / "epc_match_by_year.csv", index=False)
    agreement.to_csv(settings.outputs / "epc_match_agreement.csv", index=False)
    return {"by_year": summary, "agreement": agreement}
