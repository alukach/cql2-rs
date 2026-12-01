//! The shared operator corpus, run through SQLite.
//!
//! `operators_expected.txt` holds a query and the ids it selects, on alternating lines. Each query
//! is rendered with `to_sqlite`, bound, and run against the same records `operators_duckdb.rs`
//! uses. A query the dialect refuses (the spatial ones) is counted, and the list is checked so a
//! query cannot become unsupported without the test saying so.
use cql2::{Error, Expr, SqliteColumn, SqliteValue, ToSqliteSql};
use rusqlite::{params_from_iter, types::Value as Sql, Connection};
use serde_json::Value;
use std::fs;

fn to_sql(value: &SqliteValue) -> Sql {
    match value {
        SqliteValue::Integer(i) => Sql::Integer(*i),
        SqliteValue::Real(r) => Sql::Real(*r),
        SqliteValue::Text(t) => Sql::Text(t.clone()),
    }
}

fn connection() -> Connection {
    let conn = Connection::open_in_memory().unwrap();
    conn.execute_batch(
        "CREATE TABLE test (intfield INTEGER, textfield TEXT, floatfield REAL, boolfield INTEGER,
            datefield TEXT, ts_start TEXT, ts_end TEXT, intarrayfield TEXT, nfield TEXT)",
    )
    .unwrap();
    let data = fs::read_to_string("tests/cql2testdata.ndjson").unwrap();
    for line in data.lines() {
        let row: Value = serde_json::from_str(line).unwrap();
        conn.execute(
            "INSERT INTO test VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            rusqlite::params![
                row["intfield"].as_i64(),
                row["textfield"].as_str(),
                row["floatfield"].as_f64(),
                row["boolfield"].as_bool(),
                row["datefield"].as_str(),
                row["ts_start"].as_str(),
                row["ts_end"].as_str(),
                row["intarrayfield"].to_string(),
                row["nfield"].as_bool(),
            ],
        )
        .unwrap();
    }
    conn
}

#[test]
fn operators_sqlite_filter() {
    let conn = connection();
    let tests = fs::read_to_string("tests/operators_expected.txt").unwrap();
    let mut lines = tests.lines();
    let (mut run, mut refused, mut differs) = (0, Vec::new(), Vec::new());
    while let Some(query) = lines.next() {
        let expected = lines.next().expect("every query has an expected line");
        let expr: Expr = query.parse().unwrap();
        let columns = |name: &str| {
            Ok(match name {
                "ts_start" | "ts_end" => SqliteColumn::timestamp(format!("\"{name}\"")),
                other => SqliteColumn::new(format!("\"{other}\"")),
            })
        };
        let rendered = match expr.to_sqlite_with(&columns) {
            Ok(rendered) => rendered,
            Err(Error::Sqlite(_)) => {
                refused.push(query);
                continue;
            }
            Err(e) => panic!("'{query}': {e}"),
        };
        let sql = format!(
            "SELECT group_concat(intfield, ' ') FROM (SELECT intfield FROM test WHERE {} ORDER BY intfield)",
            rendered.sql
        );
        let ids: String = conn
            .query_row(
                &sql,
                params_from_iter(rendered.params.iter().map(to_sql)),
                |r| r.get::<_, Option<String>>(0),
            )
            .unwrap_or_else(|e| panic!("SQLite rejected '{sql}' for '{query}': {e}"))
            .unwrap_or_default();
        if ids == expected {
            run += 1;
        } else {
            differs.push(query);
        }
    }
    println!(
        "matched {run}, refused {}, differs {}",
        refused.len(),
        differs.len()
    );
    // A date column holds `YYYY-MM-DD` text, which no timestamp text equals or sorts with.
    assert!(
        differs
            .iter()
            .all(|q| q.contains("datefield") && q.contains("TIMESTAMP")),
        "only a date column compared with a timestamp may differ: {differs:#?}"
    );
    assert!(
        refused
            .iter()
            .all(|q| q.starts_with("s_") || q.contains('^') || q.starts_with("accenti")),
        "only spatial, accent and power queries may be refused: {refused:#?}"
    );
    // The counts are pinned, so a query cannot start to be refused or to differ unnoticed.
    assert_eq!((run, refused.len(), differs.len()), (144, 11, 4));
}

/// Each case runs on a real SQLite and must pick exactly the rows named.
#[test]
fn edge_cases_pick_the_right_rows() {
    let conn = Connection::open_in_memory().unwrap();
    conn.execute_batch(
        "CREATE TABLE t (id INTEGER, n INTEGER, ts TEXT, tags TEXT, name TEXT);
         INSERT INTO t VALUES
           (1, 7, '2020-01-01T00:00:06Z', '[\"x\", null]', 'École'),
           (2, 8, '2020-01-01T00:00:07Z', '[\"x\", \"y\"]', 'Ecole');",
    )
    .unwrap();
    let columns = |name: &str| {
        Ok(match name {
            "ts" => SqliteColumn::timestamp("ts"),
            other => SqliteColumn::new(other),
        })
    };
    let ids = |filter: &str| -> Vec<i64> {
        let q = filter
            .parse::<Expr>()
            .unwrap()
            .to_sqlite_with(&columns)
            .unwrap();
        let mut statement = conn
            .prepare(&format!("SELECT id FROM t WHERE {} ORDER BY id", q.sql))
            .unwrap();
        statement
            .query_map(params_from_iter(q.params.iter().map(to_sql)), |r| r.get(0))
            .unwrap()
            .collect::<Result<_, _>>()
            .unwrap()
    };
    // 7 / 2 is 3.5, not 3.
    assert_eq!(ids("n / 2 > 3.4"), [1, 2]);
    // 06.5 is after the row at 06 and before the row at 07.
    assert_eq!(ids("ts < '2020-01-01T00:00:06.5Z'"), [1]);
    assert_eq!(ids("ts >= '2020-01-01T00:00:06.5Z'"), [2]);
    // A JSON null in an array does not make a missing element look present.
    assert_eq!(ids("a_contains(tags, ('y'))"), [2]);
    assert_eq!(ids("a_containedby(tags, ('x', 'y', 'z'))"), [2]);
    // CASEI folds ASCII only, on both sides, so an accented letter matches itself.
    assert_eq!(ids("CASEI(name) LIKE CASEI('ec%')"), [2]);
    assert_eq!(ids("CASEI(name) LIKE CASEI('É%')"), [1]);
}
