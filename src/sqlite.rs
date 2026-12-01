//! SQLite dialect.
//!
//! [`ToSqliteSql::to_sqlite`] renders an expression as a `WHERE` clause with **bound parameters**:
//! every literal becomes a `?`, and the values come back in the order the `?`s appear. Nothing from
//! the expression is spliced into the SQL, so a filter taken from a request cannot change the
//! statement. Only column SQL supplied through [`SqliteColumns`] is written as given, so it must
//! come from the caller, never from a request.
//!
//! The SQL is the PostgreSQL-flavoured AST that [`ToSqlAst`] builds, with the parts SQLite reads
//! differently rewritten, as [`ToDuckSQL`](crate::ToDuckSQL) does for DuckDB:
//!
//! | CQL2 | SQLite |
//! |---|---|
//! | literals | bound parameters; `true` and `false` are `1` and `0` |
//! | timestamps and dates | bound UTC text, `YYYY-MM-DDTHH:MM:SSZ` (see below) |
//! | `LIKE` | `GLOB`, because SQLite's `LIKE` ignores case and CQL2's does not |
//! | `IN (...)` | `IN (?, ?, ...)` |
//! | `A_CONTAINS`, `A_CONTAINEDBY`, `A_OVERLAPS`, `A_EQUALS` | JSON1 `json_each` over JSON-array text |
//! | `CASEI` | `lower()`, which folds ASCII letters only |
//! | `/` | `CAST(a AS REAL) / b`, because CQL2 numbers are doubles and SQLite divides integers as integers |
//! | `%` | `a - b * CAST(CAST(a AS REAL) / b AS INTEGER)`, because SQLite's `%` is integer-only |
//!
//! Spatial functions, `ACCENTI`, `^` and every function not in this table, such as `div`, return [`Error::Sqlite`].
//!
//! # Timestamps
//!
//! SQLite has no timestamp type, so the dialect assumes a column holds RFC 3339 text in UTC, such
//! as `2020-01-01T00:00:00Z`, and compares it as text. That is correct when every stored value has
//! the same form, and it lets an index serve the comparison. A literal with a fraction of a second is
//! rounded to the whole second that keeps `<`, `<=`, `>`, `>=` and `BETWEEN` true for a column of
//! whole seconds. An equality with a fraction is an error. A column that stores fractions can
//! compare wrongly. An open interval end (`..`)
//! becomes `0000-01-01T00:00:00Z` or `9999-12-31T23:59:59Z`.
//!
//! A column marked [`SqliteColumn::timestamp`] also makes a string it is compared with read as a
//! time, so `created > '2020-01-01'` compares against `2020-01-01T00:00:00Z`.
//!
//! A date column holds `YYYY-MM-DD` text. Compare it with a `DATE` literal, which binds as
//! `YYYY-MM-DD`. Comparing it with a `TIMESTAMP` literal gives wrong answers, because no
//! timestamp text equals or sorts with a date text.
//!

use crate::{sql::func, Error, Expr, ToSqlAst};
use sqlparser::ast::{
    BinaryOperator, DataType, Expr as SqlExpr, FunctionArg, FunctionArgExpr, FunctionArguments,
    Ident, UnaryOperator, Value,
};

/// A value bound to one `?` of a [`SqliteQuery`].
#[derive(Debug, Clone, PartialEq)]
pub enum SqliteValue {
    /// A 64-bit integer. Booleans are `1` and `0`.
    Integer(i64),
    /// A floating-point number.
    Real(f64),
    /// Text.
    Text(String),
}

/// SQL with `?` placeholders, and the values to bind to them in order.
///
/// # Examples
///
/// ```
/// use cql2::{Expr, SqliteValue, ToSqliteSql};
///
/// let expr: Expr = "intfield > 90 AND textfield = 'a'".parse().unwrap();
/// let query = expr.to_sqlite().unwrap();
/// assert_eq!(query.sql, "\"intfield\" > ? AND \"textfield\" = ?");
/// assert_eq!(
///     query.params,
///     vec![SqliteValue::Integer(90), SqliteValue::Text("a".to_string())]
/// );
/// ```
#[derive(Debug, Clone, PartialEq)]
pub struct SqliteQuery {
    /// The SQL, to use as a `WHERE` clause or as a `SELECT` expression.
    pub sql: String,
    /// The values for the `?` placeholders, in the order they appear in `sql`.
    pub params: Vec<SqliteValue>,
}

/// How a property is written in SQL.
#[derive(Debug, Clone, PartialEq)]
pub struct SqliteColumn {
    /// SQL for the column, written as given: `c.title`, `"title"`, `json_extract(doc, '$.x')`.
    /// It must not come from user input.
    pub sql: String,
    /// Whether the column holds UTC timestamp text (see the [module docs](self)).
    pub timestamp: bool,
}

impl SqliteColumn {
    /// A column that is not a timestamp.
    pub fn new(sql: impl Into<String>) -> SqliteColumn {
        SqliteColumn {
            sql: sql.into(),
            timestamp: false,
        }
    }

    /// A column that holds UTC timestamp text.
    pub fn timestamp(sql: impl Into<String>) -> SqliteColumn {
        SqliteColumn {
            sql: sql.into(),
            timestamp: true,
        }
    }
}

/// Maps the properties of an expression to SQL columns.
///
/// Return an error for a property that must not be queried; it is returned to the caller of
/// [`ToSqliteSql::to_sqlite_with`] as it is. Any `Fn(&str) -> Result<SqliteColumn, Error>`
/// implements this.
///
/// # Examples
///
/// ```
/// use cql2::{Error, Expr, SqliteColumn, ToSqliteSql};
///
/// let columns = |property: &str| match property {
///     "title" => Ok(SqliteColumn::new("c.title")),
///     "created" => Ok(SqliteColumn::timestamp("c.created")),
///     other => Err(Error::Sqlite(format!("`{other}` is not queryable"))),
/// };
/// let expr: Expr = "title = 'a' AND created > '2020-01-01'".parse().unwrap();
/// let query = expr.to_sqlite_with(&columns).unwrap();
/// assert_eq!(query.sql, "c.title = ? AND c.created > ?");
///
/// let expr: Expr = "secret = 1".parse().unwrap();
/// assert!(expr.to_sqlite_with(&columns).is_err());
/// ```
pub trait SqliteColumns {
    /// The column for a property.
    fn column(&self, property: &str) -> Result<SqliteColumn, Error>;
}

impl<F> SqliteColumns for F
where
    F: Fn(&str) -> Result<SqliteColumn, Error>,
{
    fn column(&self, property: &str) -> Result<SqliteColumn, Error> {
        self(property)
    }
}

/// The columns [`ToSqliteSql::to_sqlite`] uses: each property is a quoted column of that name.
struct Quoted;

impl SqliteColumns for Quoted {
    fn column(&self, property: &str) -> Result<SqliteColumn, Error> {
        if property.is_empty() {
            return Err(Error::EmptySqlIdentifier);
        }
        Ok(SqliteColumn::new(format!(
            "\"{}\"",
            property.replace('"', "\"\"")
        )))
    }
}

/// Trait for converting expressions to SQLite SQL.
pub trait ToSqliteSql {
    /// Converts this expression to SQLite SQL, with each property a quoted column of that name.
    fn to_sqlite(&self) -> Result<SqliteQuery, Error>;

    /// Converts this expression to SQLite SQL, with `columns` saying how each property is written.
    fn to_sqlite_with(&self, columns: &dyn SqliteColumns) -> Result<SqliteQuery, Error>;
}

impl ToSqliteSql for Expr {
    /// # Examples
    ///
    /// ```
    /// use cql2::{Expr, ToSqliteSql};
    ///
    /// let expr: Expr = "t_before(ts_start, TIMESTAMP('2020-02-01T00:00:00Z'))".parse().unwrap();
    /// let query = expr.to_sqlite().unwrap();
    /// assert_eq!(query.sql, "\"ts_start\" < ?");
    /// ```
    fn to_sqlite(&self) -> Result<SqliteQuery, Error> {
        self.to_sqlite_with(&Quoted)
    }

    fn to_sqlite_with(&self, columns: &dyn SqliteColumns) -> Result<SqliteQuery, Error> {
        let mut rewriter = Rewriter {
            columns,
            params: Vec::new(),
        };
        let ast = rewriter.expr(self.to_sql_ast()?)?;
        Ok(SqliteQuery {
            sql: ast.to_string(),
            params: rewriter.params,
        })
    }
}

fn unsupported(what: impl std::fmt::Display) -> Error {
    Error::Sqlite(format!("{what} is not supported by the SQLite dialect"))
}

/// SQL written as given, which is how a [`SqlExpr::Identifier`] with no quote style prints.
fn raw(sql: impl Into<String>) -> SqlExpr {
    SqlExpr::Identifier(Ident::new(sql))
}

/// The property an identifier names. `ToSqlAst` quotes a name that needs it, and doubles each quote
/// inside it while doing so, so the doubling is undone here.
fn property(ident: &Ident) -> String {
    match ident.quote_style {
        Some(_) => ident.value.replace("\"\"", "\""),
        None => ident.value.clone(),
    }
}

/// A call to a function, named as given. `func` quotes a name that is also an SQL keyword, such as
/// `mod` and `json_array`, and SQLite does not read a quoted name as a function.
fn call(name: &str, args: &[SqlExpr]) -> SqlExpr {
    let args: Vec<String> = args.iter().map(ToString::to_string).collect();
    raw(format!("{name}({})", args.join(", ")))
}

fn placeholder() -> SqlExpr {
    SqlExpr::Value(Value::Placeholder("?".to_string()).into())
}

/// Rewrites the AST [`ToSqlAst`] builds, left to right.
///
/// The order matters: `params` is appended to as each literal is met, so it has to be visited in the
/// order it prints. A rewrite that prints its operands in another order than the AST holds them
/// calls `expr` in the printed order.
struct Rewriter<'a> {
    columns: &'a dyn SqliteColumns,
    params: Vec<SqliteValue>,
}

impl Rewriter<'_> {
    fn bind(&mut self, value: SqliteValue) -> SqlExpr {
        self.params.push(value);
        placeholder()
    }

    fn expr(&mut self, expr: SqlExpr) -> Result<SqlExpr, Error> {
        Ok(match expr {
            SqlExpr::Identifier(ident) => raw(self.columns.column(&property(&ident))?.sql),
            SqlExpr::Value(value) => self.value(value.value)?,
            SqlExpr::Nested(inner) => SqlExpr::Nested(Box::new(self.expr(*inner)?)),
            SqlExpr::IsNull(inner) => SqlExpr::IsNull(Box::new(self.expr(*inner)?)),
            SqlExpr::UnaryOp { op, expr } => match op {
                UnaryOperator::Not | UnaryOperator::Minus | UnaryOperator::Plus => {
                    SqlExpr::UnaryOp {
                        op,
                        expr: Box::new(self.expr(*expr)?),
                    }
                }
                other => return Err(unsupported(format!("the operator {other}"))),
            },
            SqlExpr::BinaryOp { left, op, right } => self.binary(*left, op, *right)?,
            SqlExpr::Between {
                expr,
                negated,
                low,
                high,
            } => {
                let timestamp = self.is_timestamp(&expr)?;
                SqlExpr::Between {
                    expr: Box::new(self.expr(*expr)?),
                    negated,
                    low: Box::new(self.operand(*low, timestamp, Round::Up)?),
                    high: Box::new(self.operand(*high, timestamp, Round::Down)?),
                }
            }
            // `a IN (...)` is `a = ANY (ARRAY[...])` in the PostgreSQL AST.
            SqlExpr::AnyOp {
                left,
                compare_op: BinaryOperator::Eq,
                right,
                ..
            } => {
                let SqlExpr::Array(array) = *right else {
                    return Err(unsupported("IN with anything but a list of values"));
                };
                let timestamp = self.is_timestamp(&left)?;
                let left = self.expr(*left)?;
                let list = array
                    .elem
                    .into_iter()
                    .map(|item| self.operand(item, timestamp, Round::Exact))
                    .collect::<Result<Vec<_>, _>>()?;
                SqlExpr::In {
                    expr: Box::new(left),
                    target: sqlparser::ast::InTarget::List(list),
                    negated: false,
                    global: false,
                }
            }
            SqlExpr::Like {
                negated,
                expr,
                pattern,
                ..
            } => self.like(negated, *expr, *pattern)?,
            SqlExpr::Function(function) => self.function(function)?,
            SqlExpr::Cast {
                expr, data_type, ..
            } => self.cast(*expr, data_type)?,
            other => return Err(unsupported(format!("`{other}`"))),
        })
    }

    fn value(&mut self, value: Value) -> Result<SqlExpr, Error> {
        Ok(match value {
            Value::Number(text, _) => {
                let value = match text.parse::<i64>() {
                    Ok(integer) => SqliteValue::Integer(integer),
                    Err(_) => SqliteValue::Real(text.parse::<f64>()?),
                };
                self.bind(value)
            }
            Value::Boolean(value) => self.bind(SqliteValue::Integer(value.into())),
            Value::SingleQuotedString(text) | Value::EscapedStringLiteral(text) => {
                self.bind(SqliteValue::Text(text))
            }
            Value::Null => SqlExpr::Value(Value::Null.into()),
            other => return Err(unsupported(format!("the value `{other}`"))),
        })
    }

    fn binary(
        &mut self,
        left: SqlExpr,
        op: BinaryOperator,
        right: SqlExpr,
    ) -> Result<SqlExpr, Error> {
        match op {
            BinaryOperator::AtArrow | BinaryOperator::ArrowAt | BinaryOperator::AtAt => {
                self.array(left, op, right)
            }
            BinaryOperator::Eq
            | BinaryOperator::NotEq
            | BinaryOperator::Lt
            | BinaryOperator::LtEq
            | BinaryOperator::Gt
            | BinaryOperator::GtEq => {
                let timestamp = self.is_timestamp(&left)? || self.is_timestamp(&right)?;
                // A literal with a fraction is rounded to the whole second that keeps the
                // comparison true for every stored whole second. Which way depends on the
                // operator, and on which side of it the literal is.
                let (round_left, round_right) = (round_for(&op, false), round_for(&op, true));
                Ok(SqlExpr::BinaryOp {
                    left: Box::new(self.operand(left, timestamp, round_left)?),
                    op,
                    right: Box::new(self.operand(right, timestamp, round_right)?),
                })
            }
            BinaryOperator::And
            | BinaryOperator::Or
            | BinaryOperator::Plus
            | BinaryOperator::Minus
            | BinaryOperator::Multiply => Ok(SqlExpr::BinaryOp {
                left: Box::new(self.expr(left)?),
                op,
                right: Box::new(self.expr(right)?),
            }),
            // CQL2 numbers are all doubles, and SQLite divides two integers as integers.
            BinaryOperator::Divide => {
                let (a, b) = (self.expr(left)?, self.expr(right)?);
                Ok(raw(format!("(CAST({a} AS REAL) / {b})")))
            }
            // SQLite's `%` turns its operands into integers, and `mod()` is in only some builds.
            // `a - b * CAST(a / b AS INTEGER)` is the remainder that keeps a fraction and the sign
            // of `a`. Both operands print twice, so both are bound twice.
            BinaryOperator::Modulo => {
                let (a, b) = (self.expr(left.clone())?, self.expr(right.clone())?);
                let (a2, b2) = (self.expr(left)?, self.expr(right)?);
                Ok(raw(format!(
                    "({a} - {b} * CAST(CAST({a2} AS REAL) / {b2} AS INTEGER))"
                )))
            }
            other => Err(unsupported(format!("the operator {other}"))),
        }
    }

    /// Whether `expr` is a column that holds timestamps.
    fn is_timestamp(&self, expr: &SqlExpr) -> Result<bool, Error> {
        match expr {
            SqlExpr::Identifier(ident) => Ok(self.columns.column(&property(ident))?.timestamp),
            _ => Ok(false),
        }
    }

    /// An operand of a comparison. A string or a date compared with a timestamp column is a time.
    fn operand(
        &mut self,
        operand: SqlExpr,
        timestamp: bool,
        round: Round,
    ) -> Result<SqlExpr, Error> {
        if let Some(text) = time_literal(&operand, timestamp) {
            return Ok(self.bind(SqliteValue::Text(timestamp_text(&text, round)?)));
        }
        self.expr(operand)
    }

    /// `LIKE` as `GLOB`. The pattern has to be a literal: it is translated, not bound as it is.
    fn like(&mut self, negated: bool, expr: SqlExpr, pattern: SqlExpr) -> Result<SqlExpr, Error> {
        // `like(casei(a), casei('Pat'))` renders as `lower(a) LIKE lower('Pat')`.
        let text = match pattern {
            SqlExpr::Value(value) => match value.value {
                Value::SingleQuotedString(text) | Value::EscapedStringLiteral(text) => text,
                _ => return Err(unsupported("LIKE with a pattern that is not a string")),
            },
            SqlExpr::Function(function) if function.name.to_string() == "lower" => {
                match function_args(&function)?.as_slice() {
                    [SqlExpr::Value(value)] => match &value.value {
                        Value::SingleQuotedString(text) | Value::EscapedStringLiteral(text) => {
                            // SQLite's `lower()` folds ASCII only, so the pattern does too.
                            text.to_ascii_lowercase()
                        }
                        _ => return Err(unsupported("LIKE with a pattern that is not a string")),
                    },
                    _ => return Err(unsupported("LIKE with a pattern that is not a string")),
                }
            }
            _ => return Err(unsupported("LIKE with a pattern that is not a literal")),
        };
        let left = self.expr(expr)?;
        let pattern = self.bind(SqliteValue::Text(like_to_glob(&text)));
        Ok(SqlExpr::BinaryOp {
            left: Box::new(left),
            op: BinaryOperator::Custom(if negated { "NOT GLOB" } else { "GLOB" }.to_string()),
            right: Box::new(pattern),
        })
    }

    fn function(&mut self, function: sqlparser::ast::Function) -> Result<SqlExpr, Error> {
        let name = function.name.to_string();
        match name.as_str() {
            "lower" => {
                let args = function_args(&function)?
                    .into_iter()
                    .map(|arg| self.expr(arg))
                    .collect::<Result<Vec<_>, _>>()?;
                func(&name, args)
            }
            "power" => Err(unsupported(
                "`^`: it needs SQLite math functions, which not every build has",
            )),
            "strip_accents" => Err(unsupported("ACCENTI")),
            name if name.starts_with("st_") => Err(unsupported("spatial functions")),
            other => Err(unsupported(format!("the function `{other}`"))),
        }
    }

    /// A cast of a literal: how `ToSqlAst` writes a timestamp or a date.
    fn cast(&mut self, expr: SqlExpr, data_type: DataType) -> Result<SqlExpr, Error> {
        let SqlExpr::Value(value) = expr else {
            return Err(unsupported("a cast of anything but a literal"));
        };
        let (Value::SingleQuotedString(text) | Value::EscapedStringLiteral(text)) = value.value
        else {
            return Err(unsupported("a cast of anything but a string"));
        };
        match data_type {
            DataType::Timestamp(..) => {
                Ok(self.bind(SqliteValue::Text(timestamp_text(&text, Round::Down)?)))
            }
            DataType::Date => Ok(self.bind(SqliteValue::Text(text))),
            // How `ToSqlAst` writes an infinity or a NaN, which SQLite has no spelling for.
            DataType::Double(_) => Err(Error::NonFiniteNumber(match text.as_str() {
                "Infinity" => f64::INFINITY,
                "-Infinity" => f64::NEG_INFINITY,
                _ => f64::NAN,
            })),
            other => Err(unsupported(format!("a cast to {other}"))),
        }
    }

    /// The array predicates, over JSON-array text.
    ///
    /// An operand is a column holding a JSON array, or an array literal, which becomes
    /// `json_array(?, ...)`. Each predicate is written so its operands print in the order its
    /// operands are rewritten, which keeps `params` in step with the `?`s.
    fn array(
        &mut self,
        left: SqlExpr,
        op: BinaryOperator,
        right: SqlExpr,
    ) -> Result<SqlExpr, Error> {
        // `a_contains(l, r)` is "every element of r is in l", so r prints first.
        let (first, second, exists) = match op {
            BinaryOperator::AtArrow => (right, left, false),
            BinaryOperator::ArrowAt => (left, right, false),
            _ => (left, right, true),
        };
        let first = self.json_array(first)?;
        let second = self.json_array(second)?;
        // `IS`, not `=`: a JSON null in an array must not turn the test into NULL.
        let not = if exists { "" } else { "NOT " };
        Ok(raw(format!(
            "{not}EXISTS (SELECT 1 FROM json_each({first}) AS x WHERE {not}EXISTS (SELECT 1 FROM json_each({second}) AS y WHERE y.value IS x.value))"
        )))
    }

    fn json_array(&mut self, operand: SqlExpr) -> Result<SqlExpr, Error> {
        match operand {
            SqlExpr::Array(array) => {
                let items = array
                    .elem
                    .into_iter()
                    .map(|item| self.expr(item))
                    .collect::<Result<Vec<_>, _>>()?;
                Ok(call("json_array", &items))
            }
            SqlExpr::Identifier(_) => self.expr(operand),
            other => Err(unsupported(format!(
                "`{other}` as an array; use an array literal or a property"
            ))),
        }
    }
}

/// The text of a timestamp literal: a cast to a timestamp, or, when compared with a timestamp
/// column (`timestamp`), a string or a cast to a date.
fn time_literal(expr: &SqlExpr, timestamp: bool) -> Option<String> {
    let literal = |expr: &SqlExpr| match expr {
        SqlExpr::Value(value) => match &value.value {
            Value::SingleQuotedString(text) | Value::EscapedStringLiteral(text) => {
                Some(text.clone())
            }
            _ => None,
        },
        _ => None,
    };
    match expr {
        SqlExpr::Cast {
            expr,
            data_type: DataType::Timestamp(..),
            ..
        } => literal(expr),
        SqlExpr::Cast {
            expr,
            data_type: DataType::Date,
            ..
        } if timestamp => literal(expr),
        other if timestamp => literal(other),
        _ => None,
    }
}

/// How a timestamp with a fraction of a second becomes whole seconds.
#[derive(Clone, Copy)]
enum Round {
    /// To the second before. For `<=` and `>` against a column of whole seconds.
    Down,
    /// To the second after. For `<` and `>=`.
    Up,
    /// A fraction is an error, because no whole second equals it.
    Exact,
}

/// The rounding that keeps `column <op> literal` true for each stored whole second.
fn round_for(op: &BinaryOperator, literal_on_right: bool) -> Round {
    // `literal < column` reads as `column > literal`.
    let op = match (op, literal_on_right) {
        (BinaryOperator::Lt, false) => &BinaryOperator::Gt,
        (BinaryOperator::LtEq, false) => &BinaryOperator::GtEq,
        (BinaryOperator::Gt, false) => &BinaryOperator::Lt,
        (BinaryOperator::GtEq, false) => &BinaryOperator::LtEq,
        (op, _) => op,
    };
    match op {
        BinaryOperator::Lt | BinaryOperator::GtEq => Round::Up,
        BinaryOperator::LtEq | BinaryOperator::Gt => Round::Down,
        _ => Round::Exact,
    }
}

fn function_args(function: &sqlparser::ast::Function) -> Result<Vec<SqlExpr>, Error> {
    let FunctionArguments::List(list) = &function.args else {
        return Err(unsupported("a function without an argument list"));
    };
    list.args
        .iter()
        .map(|arg| match arg {
            FunctionArg::Unnamed(FunctionArgExpr::Expr(expr)) => Ok(expr.clone()),
            _ => Err(unsupported("a named or wildcard function argument")),
        })
        .collect()
}

/// A timestamp as UTC text, `YYYY-MM-DDTHH:MM:SSZ`.
///
/// A date is its first instant, and a date and time without an offset is read as UTC. `round` says
/// what to do with a fraction of a second.
fn timestamp_text(text: &str, round: Round) -> Result<String, Error> {
    use jiff::{civil, tz::TimeZone, SignedDuration, Timestamp};
    let text = text.trim();
    match text {
        "infinity" | ".." => return Ok("9999-12-31T23:59:59Z".to_string()),
        "-infinity" => return Ok("0000-01-01T00:00:00Z".to_string()),
        _ => {}
    }
    let timestamp = if let Ok(timestamp) = text.parse::<Timestamp>() {
        timestamp
    } else {
        // jiff's `Date` parser accepts a date and time and drops the time, so a bare date is told
        // apart first.
        let datetime = if text.contains(['T', 't', ' ']) {
            text.parse::<civil::DateTime>()?
        } else {
            text.parse::<civil::Date>()?.at(0, 0, 0, 0)
        };
        datetime.to_zoned_datetime(TimeZone::UTC)?.timestamp()
    };
    let timestamp = if timestamp.subsec_nanosecond() == 0 {
        timestamp
    } else {
        match round {
            Round::Down => timestamp,
            Round::Up => timestamp.checked_add(SignedDuration::from_secs(1))?,
            Round::Exact => {
                return Err(unsupported(format!(
                    "`{text}` in an equality, because it has a fraction of a second"
                )))
            }
        }
    };
    Ok(timestamp.strftime("%Y-%m-%dT%H:%M:%SZ").to_string())
}

/// A CQL2 `LIKE` pattern (`%`, `_`, `\` to escape) as a `GLOB` pattern.
fn like_to_glob(pattern: &str) -> String {
    let mut glob = String::new();
    let mut chars = pattern.chars();
    while let Some(c) = chars.next() {
        let literal = match c {
            '%' => {
                glob.push('*');
                continue;
            }
            '_' => {
                glob.push('?');
                continue;
            }
            '\\' => chars.next().unwrap_or('\\'),
            c => c,
        };
        match literal {
            // GLOB's own wildcards, as literal characters.
            '*' | '?' | '[' => {
                glob.push('[');
                glob.push(literal);
                glob.push(']');
            }
            c => glob.push(c),
        }
    }
    glob
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sqlite(text: &str) -> SqliteQuery {
        text.parse::<Expr>()
            .unwrap()
            .to_sqlite()
            .unwrap_or_else(|e| panic!("{text}: {e}"))
    }

    fn int(n: i64) -> SqliteValue {
        SqliteValue::Integer(n)
    }

    fn text(s: &str) -> SqliteValue {
        SqliteValue::Text(s.to_string())
    }

    #[test]
    fn literals_are_bound_in_order() {
        let q = sqlite("a = 1 AND b = 'x' AND c > 2.5 AND d = true");
        assert_eq!(q.sql, "\"a\" = ? AND \"b\" = ? AND \"c\" > ? AND \"d\" = ?");
        assert_eq!(
            q.params,
            vec![int(1), text("x"), SqliteValue::Real(2.5), int(1)]
        );
    }

    #[test]
    fn a_quote_in_a_value_is_data() {
        let q = sqlite("a = 'it''s'");
        assert_eq!(q.sql, "\"a\" = ?");
        assert_eq!(q.params, vec![text("it's")]);
    }

    #[test]
    fn a_quote_in_a_property_name_is_escaped() {
        let expr = Expr::Operation {
            op: "=".to_string(),
            args: vec![
                Box::new(Expr::Property {
                    property: "a\"b".to_string(),
                }),
                Box::new(Expr::Float(1.0)),
            ],
        };
        assert_eq!(expr.to_sqlite().unwrap().sql, "\"a\"\"b\" = ?");
    }

    #[test]
    fn grouping_is_kept() {
        let q = sqlite("a = 1 AND (b = 2 OR c = 3)");
        assert_eq!(q.sql, "\"a\" = ? AND (\"b\" = ? OR \"c\" = ?)");
        let q = sqlite("NOT (a = 1)");
        assert_eq!(q.sql, "NOT \"a\" = ?");
    }

    #[test]
    fn between_in_and_is_null() {
        let q = sqlite("a BETWEEN 1 AND 5");
        assert_eq!(q.sql, "\"a\" BETWEEN ? AND ?");
        assert_eq!(q.params, vec![int(1), int(5)]);
        let q = sqlite("a IN (1, 2, 3)");
        assert_eq!(q.sql, "\"a\" IN (?, ?, ?)");
        assert_eq!(q.params, vec![int(1), int(2), int(3)]);
        assert_eq!(sqlite("a IS NULL").sql, "\"a\" IS NULL");
    }

    #[test]
    fn like_is_a_case_sensitive_glob() {
        let q = sqlite("a LIKE 'it_m%'");
        assert_eq!(q.sql, "\"a\" GLOB ?");
        assert_eq!(q.params, vec![text("it?m*")]);
        // An escaped wildcard is the character itself, and GLOB's own wildcards are escaped.
        assert_eq!(sqlite(r"a LIKE 'a\_b'").params, vec![text("a_b")]);
        assert_eq!(sqlite("a LIKE 'a*b?[c'").params, vec![text("a[*]b[?][[]c")]);
    }

    #[test]
    fn casei_folds_both_sides() {
        let q = sqlite("CASEI(a) LIKE CASEI('It%')");
        assert_eq!(q.sql, "lower(\"a\") GLOB ?");
        assert_eq!(q.params, vec![text("it*")]);
        assert_eq!(
            sqlite("CASEI(a) = CASEI('X')").sql,
            "lower(\"a\") = lower(?)"
        );
    }

    #[test]
    fn arithmetic() {
        let q = sqlite("a + b * 2 > 4");
        assert_eq!(q.sql, "\"a\" + \"b\" * ? > ?");
        assert_eq!(q.params, vec![int(2), int(4)]);
    }

    #[test]
    fn timestamps_are_utc_text() {
        let q = sqlite("ts > TIMESTAMP('2020-01-01T02:00:00+02:00')");
        assert_eq!(q.params, vec![text("2020-01-01T00:00:00Z")]);
        let q = sqlite("ts < DATE('2020-01-01')");
        assert_eq!(q.params, vec![text("2020-01-01")]);
    }

    #[test]
    fn temporal_relations_use_text_bounds() {
        let q = sqlite("t_intersects(interval(a, b), interval('2020-01-01T00:00:00Z', '..'))");
        assert_eq!(q.sql, "(\"a\" <= ? AND \"b\" >= ?)");
        assert_eq!(
            q.params,
            vec![text("9999-12-31T23:59:59Z"), text("2020-01-01T00:00:00Z")]
        );
        let q = sqlite("t_before(ts, DATE('2020-02-01'))");
        assert_eq!(q.sql, "\"ts\" < ?");
        assert_eq!(q.params, vec![text("2020-02-01T00:00:00Z")]);
    }

    #[test]
    fn a_string_compared_with_a_timestamp_column_is_a_time() {
        let columns = |p: &str| match p {
            "created" => Ok(SqliteColumn::timestamp("c.created")),
            other => Ok(SqliteColumn::new(other)),
        };
        let expr: Expr = "created > '2020-01-01' AND name = '2020-01-01'"
            .parse()
            .unwrap();
        let q = expr.to_sqlite_with(&columns).unwrap();
        assert_eq!(q.sql, "c.created > ? AND name = ?");
        assert_eq!(
            q.params,
            vec![text("2020-01-01T00:00:00Z"), text("2020-01-01")]
        );
        let expr: Expr = "created BETWEEN '2020-01-01' AND '2021-01-01'"
            .parse()
            .unwrap();
        assert_eq!(
            expr.to_sqlite_with(&columns).unwrap().params,
            vec![text("2020-01-01T00:00:00Z"), text("2021-01-01T00:00:00Z")]
        );
    }

    #[test]
    fn array_predicates_use_json_each() {
        let q = sqlite("a_overlaps(tags, ('x', 'y'))");
        assert_eq!(
            q.sql,
            "EXISTS (SELECT 1 FROM json_each(\"tags\") AS x WHERE EXISTS (SELECT 1 FROM json_each(json_array(?, ?)) AS y WHERE y.value IS x.value))"
        );
        assert_eq!(q.params, vec![text("x"), text("y")]);
        // `a_contains(l, r)`: r is the one iterated, so it prints, and binds, first.
        let q = sqlite("a_contains(tags, ('x', 'y'))");
        assert_eq!(
            q.sql,
            "NOT EXISTS (SELECT 1 FROM json_each(json_array(?, ?)) AS x WHERE NOT EXISTS (SELECT 1 FROM json_each(\"tags\") AS y WHERE y.value IS x.value))"
        );
        assert_eq!(q.params, vec![text("x"), text("y")]);
        // `a_equals` is both directions, so each operand is bound twice.
        let q = sqlite("a_equals(tags, ('x'))");
        assert_eq!(q.params, vec![text("x"), text("x")]);
    }

    #[test]
    fn division_is_in_floats() {
        let q = sqlite("a / 2 = 3.5");
        assert_eq!(q.sql, "(CAST(\"a\" AS REAL) / ?) = ?");
    }

    #[test]
    fn a_fraction_of_a_second_rounds_toward_the_true_side() {
        let columns = |p: &str| Ok(SqliteColumn::timestamp(p.to_string()));
        let params = |filter: &str| {
            filter
                .parse::<Expr>()
                .unwrap()
                .to_sqlite_with(&columns)
                .unwrap()
                .params
        };
        let (down, up) = (
            vec![text("2020-01-01T00:00:06Z")],
            vec![text("2020-01-01T00:00:07Z")],
        );
        assert_eq!(params("ts < '2020-01-01T00:00:06.5Z'"), up);
        assert_eq!(params("ts >= '2020-01-01T00:00:06.5Z'"), up);
        assert_eq!(params("ts <= '2020-01-01T00:00:06.5Z'"), down);
        assert_eq!(params("ts > '2020-01-01T00:00:06.5Z'"), down);
        // With the literal first, the operator reads the other way.
        assert_eq!(params("'2020-01-01T00:00:06.5Z' > ts"), up);
        assert_eq!(params("'2020-01-01T00:00:06.5Z' <= ts"), up);
        assert_eq!(
            params("ts BETWEEN '2020-01-01T00:00:06.5Z' AND '2020-01-01T00:00:06.5Z'"),
            vec![up[0].clone(), down[0].clone()]
        );
        // An offsetless date and time is rounded the same way.
        assert_eq!(params("ts < '2020-01-01T00:00:06.5'"), up);
        let expr: Expr = "ts = '2020-01-01T00:00:06.5Z'".parse().unwrap();
        assert!(expr.to_sqlite_with(&columns).is_err());
    }

    #[test]
    fn a_space_separated_date_and_time_keeps_its_time() {
        let columns = |p: &str| Ok(SqliteColumn::timestamp(p.to_string()));
        let expr: Expr = "ts < '2020-01-01 12:30:00'".parse().unwrap();
        assert_eq!(
            expr.to_sqlite_with(&columns).unwrap().params,
            vec![text("2020-01-01T12:30:00Z")]
        );
    }

    #[test]
    fn casei_folds_the_pattern_as_sqlite_does() {
        assert_eq!(sqlite("CASEI(a) LIKE CASEI('É%')").params, vec![text("É*")]);
    }

    #[test]
    fn what_sqlite_cannot_do_is_an_error() {
        for filter in [
            "s_intersects(geom, POINT(0 0))",
            "ACCENTI(a) = ACCENTI('x')",
            "foo(a) = 1",
        ] {
            let error = filter.parse::<Expr>().unwrap().to_sqlite().unwrap_err();
            assert!(matches!(error, Error::Sqlite(_)), "{filter}: {error}");
        }
        // A pattern that is not a literal cannot be translated to GLOB.
        let expr: Expr = "a LIKE b".parse().unwrap();
        assert!(expr.to_sqlite().is_err());
        // An infinity has no SQLite spelling.
        let expr = Expr::Operation {
            op: ">".to_string(),
            args: vec![
                Box::new(Expr::Property {
                    property: "a".to_string(),
                }),
                Box::new(Expr::Float(f64::INFINITY)),
            ],
        };
        assert!(matches!(expr.to_sqlite(), Err(Error::NonFiniteNumber(_))));
    }

    #[test]
    fn a_column_resolver_can_refuse_a_property() {
        let columns =
            |p: &str| Err::<SqliteColumn, _>(Error::Sqlite(format!("`{p}` is not queryable")));
        let expr: Expr = "secret = 1".parse().unwrap();
        let error = expr.to_sqlite_with(&columns).unwrap_err();
        assert_eq!(error.to_string(), "`secret` is not queryable");
    }
}
