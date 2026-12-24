# 简律 (Jian / JianLv) Step 1A（`v0.2.0-alpha.1`）详细设计与测试用例规格书（Rev.3 · 定稿）

> **文档状态**：Rev.3 定稿（已通过 `Gemini Carbon (High)` 两轮独立对抗评审并闭环全部问题，待主人落【准】后即可动工编码）  
> **所属里程碑**：`docs/roadmap-to-1.0.md`（Rev.4）Step 1 (`v0.2.0`) 第一阶段 **1A：核心代数类型、精确位宽整数、`10^8` 定点量纲、无堆栈容器与有界循环**  
> **代码基线**：`d:\UGit\Rust\jian` (`v0.1.0`, commit `8e1ddde`)  
> **外部对拍基准**：`d:\UGit\Rust\rust_quant\crates\quant-core\src\{fixed.rs, session_calendar.rs}`

---

## 1. 目标、范围边界与架构前置约束

### 1.1 Step 1A 明确交付范围

Step 1A 为 Step 1 (`v0.2.0`) 四个子阶段（1A/1B/1C/1D）中的第一块基石，聚焦**单文件内的核心值类型体系、表达式控制流、`10^8` 定点量纲与零堆分配容器**：

1. **代数数据类型与单元类型**：`Unit`（唯一值 `()`）、`struct`、`enum`（支持单元变体、具名结构体变体、元组变体及空枚举 `enum Empty {}`）、内置泛型 `Option<T>` 与 `Result<T, E>`，以及错误/空值传播后缀运算符 `?`。
2. **面向表达式的控制流**：支持表达式形态的 `if` / `else if` / `else` 与穷尽 `match`（含编译期穷尽检查 `E_MATCH_NON_EXHAUSTIVE`、不可达分支告警 `W_MATCH_UNREACHABLE_ARM`、通用链式字段访问 `expr.field`），同时**保留函数体层级强制显式 `return <expr>;` 的单一规范铁律**（`-> Unit` 函数必须显式 `return ();`）。
3. **精确位宽整数与广义区间精化**：`I8`、`I16`、`I32`、`I64`（`Int` 为 `I64` 严格别名）、`I128`、`U8`、`U16`、`U32`、`U64`；禁止跨位宽隐式截断/扩宽（统一使用 `T::from(x)` 无损扩宽与 `T::try_from(x) -> Option<T>` 检查收窄）；将闭区间精化 `T<min..=max>` 推广至所有精确整数与定点单位；彻底修复 `i64::MIN` / `i8::MIN` / `i128::MIN` / 定点最小负值字面量扫描与 `Bps` 一元取负边界缺陷。
4. **一等 `10^8` 定点量纲体系**：新增顶层声明 `unit Name = Fixed<scale = S> [suffix <tag>];`（内置预声明 `Price` / `px`、`Qty` / `qty`、`Notional` / `nt`，均为 `scale = 8`）；支持无浮点十进制后缀字面量（如 `3500.50_px`、`10.5_qty`、`0.001_px`）；全量切换至 `i128` 中间积缩放与默认检查溢出语义（杜绝静默回绕与截断），并借助一等 `I128` 与 `%` 取模运算以零领域膨胀的方式在纯简律中位级忠实表达金融算法。
5. **零堆分配栈上定长容器与有界循环**：
   - `Array<T, N>`（定长栈数组）、`Slice<T>`（**仅由 `Array<T, N>` 或已有 `Slice<T>` 派生的非逃逸只读视图，零 `'a` 生命周期标注**）、`FixedStr<N>`（定长 UTF-8 栈字符串）、`RingBuf<T, N>`（定长覆盖式环形缓冲）；
   - 有界终止循环 `for i in start..end` / `for i in start..=end` / `for item in coll`（支持 `_` 丢弃绑定与 `break` / `continue`，无无界 `while true`），以及显式可变局部绑定 `let mut` 与单一赋值语句 `target = expr;`。
6. **最小可运行临时后端与 LSP 同步**：在保持 `#![forbid(unsafe_code)]` 与零第三方依赖的前提下，仅对即将于 Step 2 退役的 `src/codegen.rs` 做薄映射，确保全部 Step 1A 核心特性与 `quant_core` 真实定点/日历对拍向量在 `rustc -D warnings` 下 100% 实跑验真；同步扩展 `src/lsp.rs` 支持新顶层项及 `::` 限定符解析。

### 1.2 明确非目标与后续衔接

- ❌ **不进入 1A**：默认 Move 所有权跟踪、极简 `trait` 与惰性 `Iterator`（归 **1B**）；
- ❌ **不进入 1A**：`state machine` 一等值类型化、`state module` / `hotfix module` 隔离、目录即模块、三档可见性与 `Jian.toml` / `Jian.lock`（归 **1C**）；
- ❌ **不进入 1A**：`jian fmt` 与统一 `tests/ui/` 快照目录框架（归 **1D**；1A 先于 `tests/` 落地 §7 全部 **60 组**可证伪单测与端到端测试，1D 阶段将此 60+ 组正反例全量迁入并锁定为 L1 `tests/ui/` 快照门禁）；
- ❌ **不进入 1A**：自定义泛型 `struct Foo<T>` / `enum Bar<T>` / 泛型函数 `fn f<T>`（1A 仅内置 `Option<T>`、`Result<T, E>`、`Array<T, N>`、`Slice<T>`、`FixedStr<N>`、`RingBuf<T, N>`）；
- ❌ **不进入 1A**：`match` 守卫分支 `pat if cond => ...`（留待 Step 6 SMT 完备性证明）、复合赋值糖（`+=` / `-=`）、`as` 强制截断转换与裸浮点字面量（`3.14`）。

---

## 2. 词法设计（`src/lexer.rs`）

### 2.1 新增关键字口径（9 个硬保留关键字 + 2 个上下文词）

- **硬保留关键字**：在 v0.1.0 原有 19 个关键字基础上新增 **9 个**，总计 **28 个**：
  ```text
  struct    enum      unit      match     mut
  for       in        break     continue
  ```
- **上下文敏感词（2 个，不占全局保留字）**：
  - `scale`：仅在 `Fixed<scale = S>` 类型构造内识别；
  - `suffix`：仅在 `unit Name = Fixed<scale = S> suffix tag;` 顶层声明内识别；用户仍可正常将其用作结构体字段或变量名。
- **内置类型名**：`Unit`、`I8..I64`、`I128`、`U8..U64`、`Int`、`Bool`、`Str`、`Price`、`Qty`、`Notional`、`Bps`、`Option`、`Result`、`Array`、`Slice`、`FixedStr`、`RingBuf`、`Fixed` 均为普通 `Ident`，在语义阶段按类型命名空间解析。

### 2.2 新增标点与运算符 Token（7 个）

| 符号 | `TokenKind` | 用途 |
| :--- | :--- | :--- |
| `::` | `ColonColon` | 枚举变体路径 `Enum::Variant`、关联构造/转换路径（含泛型路径如 `FixedStr<8>::from_str`、`RingBuf<I32, 3>::new`） |
| `=>` | `FatArrow` | `match` 分支箭头 `pat => expr` |
| `?` | `Question` | `Option<T>` / `Result<T, E>` 错误与空值传播后缀运算符 |
| `%` | `Percent` | 整数与同量纲定点取模运算符 |
| `..` | `DotDot` | 半开区间（`for i in 0..n`）及结构体模式忽略剩余字段（`{ a, .. }`） |
| `\|` | `Pipe` | `match` 或模式分隔符（`P1 \| P2`）；`\|\|` 仍优先匹配 `OrOr` |
| `_` | `Underscore` | 精确单字符 `_` 扫描为独立 Token，用于 `match` 通配符、`for _ in` 丢弃迭代变量与 `let _: T = ...;` 丢弃绑定（多字符如 `_tmp` 仍为 `Ident`） |

### 2.3 严格数字扫描状态机（修复 `i64::MIN` 与下划线贪婪冲突）

```rust
pub enum TokenKind {
    // 原始无符号整数字面量（保持 u128 精度，交由折叠/定型层合并一元负号）
    IntLit { raw: u128, suffix: Option<String> },
    // 定点十进制字面量（必须携带后缀，如 3500.50_px）
    DecLit { int_part: String, frac_part: String, suffix: String },
    // ...
}
```

**词法扫描精确规则（禁止贪婪吞噬后缀下划线）**：
1. **数字段扫描函数 `scan_digits()`**：
   - 首位必为 ASCII 数字 `[0-9]`；
   - 循环推进：若当前字节为 `[0-9]` 则纳入数字；若当前字节为 `_` **且下一字节为 `[0-9]`**，跳过 `_` 并继续纳入下一数字（严格满足 `DIGIT ( "_" DIGIT )*`）；
   - 若当前字节为 `_` 且下一字节为 `_`（如 `1__000`）或既非数字也非 ASCII 字母（如 `100_`），立即消费非法尾段并报 `E_LEX_INVALID_NUMBER`；
   - 若当前字节为 `_` 且下一字节为 `[a-zA-Z]`，**停止数字段扫描**，将 `_` 留给第 3 步后缀扫描！
2. **小数点前瞻（防误吞 `..` / `..=` / `.method()`）**：
   - 整数段结束后，仅当当前字节为 `.` **且下一字节为 `[0-9]`** 时进入小数段扫描（复用 `scan_digits()`）；否则不消费 `.`，使 `0..10`、`0..=255_u8`、`100.checked_add(1)` 无歧义切分。
3. **单一规范后缀扫描 `_<suffix>`**：
   - 若紧随数字段后为 `_` 且下一字节为 `[a-zA-Z]`：消费 `_` 后连续扫描 `[a-zA-Z0-9_]*` 作为完整候选后缀；若候选后缀内部包含 `_`（如 `42_u32_bad`），报 `E_LEX_INVALID_NUMBER`；否则记录 `suffix = Some(tag)`。
   - 若数字段后**无 `_` 直接紧跟 `[a-zA-Z]`**（如 `42u32`、`3.14f64`），消费连续字母数字段并报 `E_LEX_INVALID_NUMBER`（提示统一使用 `_` 后缀如 `42_u32`）。
   - 若扫描了小数段但 `suffix == None`（如 `3.14`），报 `E_LEX_FLOAT_FORBIDDEN`。
4. **整数字面量 `u128` 溢出**：整数段解析为 `u128` 溢出时报 `E_LEX_INT_OVERFLOW`。

---

## 3. 形式化语法增量（EBNF，锚定 `src/parser.rs`）

### 3.1 顶层声明扩展

```ebnf
Item             ::= EffectDecl
                   | FnDecl
                   | StateMachineDecl
                   | StructDecl
                   | EnumDecl
                   | UnitDecl ;

StructDecl       ::= "struct" IDENT FieldBlock ;

EnumDecl         ::= "enum" IDENT "{" ( EnumVariant ( "," EnumVariant )* ","? )? "}" ;
EnumVariant      ::= IDENT                                   (* 单元变体 *)
                   | IDENT "(" TypeList? ")"                 (* 元组变体 *)
                   | IDENT FieldBlock ;                      (* 具名结构体变体 *)
TypeList         ::= Type ( "," Type )* ","? ;

UnitDecl         ::= "unit" IDENT "=" "Fixed" "<" "scale" "=" BARE_INT_LIT ">" ( "suffix" IDENT )? ";" ;
```

> **无后缀整数约束（`BARE_INT_LIT`）**：`Fixed<scale = S>`、`Array<T, N>`、`FixedStr<N>`、`RingBuf<T, N>` 及 `[init; N]` 中的常量整数必须为**无后缀 `IntLit`（`suffix == None`）**，带后缀（如 `Array<I32, 4_px>`）直接报 `E_PARSE_EXPECTED_INT`。

### 3.2 类型引用扩展

```ebnf
Type             ::= "Unit"
                   | "Bool"
                   | "Str"
                   | ScalarIntType ( "<" ScalarBound "..=" ScalarBound ">" )?
                   | "Bps" "<" ScalarBound "..=" ScalarBound ">"
                   | "Option" "<" Type ">"
                   | "Result" "<" Type "," Type ">"
                   | "Array" "<" Type "," BARE_INT_LIT ">"
                   | "Slice" "<" Type ">"
                   | "FixedStr" "<" BARE_INT_LIT ">"
                   | "RingBuf" "<" Type "," BARE_INT_LIT ">"
                   | IDENT ( "<" ScalarBound "..=" ScalarBound ">" )? ;  (* struct / enum / unit 含定点精化 *)

ScalarIntType    ::= "Int" | "I8" | "I16" | "I32" | "I64" | "I128" | "U8" | "U16" | "U32" | "U64" ;
ScalarBound      ::= "-"? ( DEC_LIT | INT_LIT ) ;
```

> **精化边界后缀校验**：Checker 按基类型校验 `ScalarBound`：对精确整数与 `Bps`，要求整数字面量（允许无后缀或同位宽后缀）；对 `Fixed` 单位（如 `Price<...>`），同样严格执行 §4.3.2 铁律——非零界值必须携带匹配单位后缀（如 `Price<0..=10000.00_px>`），非零无后缀裸整数（如 `Price<10..=100>`）报 `E_FIXED_LITERAL_REQUIRED`。

### 3.3 语句、赋值与有界循环

```ebnf
Stmt             ::= LetStmt
                   | AssignStmt
                   | IfStmt
                   | MatchStmt
                   | ForStmt
                   | BreakStmt
                   | ContinueStmt
                   | ReturnStmt
                   | ExprStmt ;

BindingName      ::= IDENT | "_" ;
LetStmt          ::= "let" "mut"? BindingName ":" Type "=" Expr ";" ;
AssignStmt       ::= AssignTarget "=" Expr ";" ;
AssignTarget     ::= IDENT ( "." IDENT | "[" Expr "]" )* ;

IfStmt           ::= "if" ExprNoStruct Block ( "else" ( IfStmt | Block ) )? ;
MatchStmt        ::= "match" ExprNoStruct "{" MatchArm* "}" ;
ForStmt          ::= "for" BindingName "in" ForSource Block ;
ForSource        ::= ExprNoStruct ( ".." | "..=" ) ExprNoStruct
                   | ExprNoStruct ;
BreakStmt        ::= "break" ";" ;
ContinueStmt     ::= "continue" ";" ;
ReturnStmt       ::= "return" Expr ";" ;                     (* 若遇到 `return;` 给出专属 hint 提示补全 `return ();` *)
ExprStmt         ::= Expr ";" ;
```

### 3.4 表达式、块求值消歧、泛型路径与 `match`

```ebnf
Expr             ::= OrExpr ;
(* 二元优先级：|| < && < == != < <= > >= < + - < * / % *)
MulExpr          ::= UnaryExpr ( ( "*" | "/" | "%" ) UnaryExpr )* ;
UnaryExpr        ::= ( "-" | "!" ) UnaryExpr
                   | PostfixExpr ;

PostfixExpr      ::= PrimaryExpr PostfixOp* ;
PostfixOp        ::= "." IDENT "(" CallArgs? ")"             (* 方法调用 / Effect 调用 *)
                   | "." IDENT                               (* 通用链式字段访问 *)
                   | "[" Expr "]"                            (* Array / Slice 下标索引；RingBuf 请用 .get(i) *)
                   | "?" ;                                   (* Option / Result 传播 *)

PrimaryExpr      ::= INT_LIT
                   | DEC_LIT
                   | "true" | "false" | STR_LIT
                   | "(" ")"                                 (* Unit 字面量 () *)
                   | "(" Expr ")"
                   | "[" Expr ";" BARE_INT_LIT "]"           (* 数组重复初始化 [init; N] *)
                   | "[" ( Expr ( "," Expr )* ","? )? "]"    (* 数组字面量 [e1, e2]；空 [] 由 Checker 报 E_INVALID_CAPACITY *)
                   | IfExpr
                   | MatchExpr
                   | ( "state" | "event" ) "." IDENT
                   | PathPrimary ;

PathTypeArgs     ::= "<" TypeOrConst ( "," TypeOrConst )* ","? ">" ;
TypeOrConst      ::= Type | BARE_INT_LIT ;

PathPrimary      ::= IDENT PathTypeArgs? "::" IDENT
                     ( "(" CallArgs? ")"
                     | "{" FieldInits? "}"                   (* 仅 allow_struct_lit == true *)
                     )?
                   | IDENT "{" FieldInits? "}"               (* 仅 allow_struct_lit == true *)
                   | IDENT "(" CallArgs? ")"
                   | IDENT ;

IfExpr           ::= "if" ExprNoStruct ValueBlock "else" ( IfExpr | ValueBlock ) ;
MatchExpr        ::= "match" ExprNoStruct "{" MatchArm* "}" ;
MatchArm         ::= Pattern ( "|" Pattern )* "=>" ( ValueBlock ","? | Expr ( "," | &("}") ) ) ;
ValueBlock       ::= "{" ValueBlockItem* "}" ;
```

**四大关键语法消歧规则（100% 确定性、零回溯死循环）**：
1. **`PathTypeArgs` vs `<` 比较运算符消歧**：在 `parse_primary` 扫到 `IDENT` 且下一 Token 为 `<` 时，保存当前游标 `pos` 执行受限前瞻（不产生错误诊断）：若能完整解析出 `PathTypeArgs` 且紧随其后的 Token 为 `::`，则提交为泛型路径（支持 `FixedStr<8>::from_str("rb2705")`、`RingBuf<I32, 3>::new()`、`Option<I32>::None`）；否则立即回退游标至 `pos`，将其作为普通 `ExprKind::Ident`，把 `<` 留给外层 `parse_cmp`（因 `a < b > ::c` 在简律中永不合法，零误判）。
2. **`ExprNoStruct` 统一门控结构体与枚举结构体变体**：在 `if <cond>`、`match <scrutinee>`、`for _ in <source>`、`when <guard>` 中均传入 `allow_struct_lit = false`，同时禁用 `IDENT { ... }` **与** `IDENT PathTypeArgs? "::" IDENT { ... }`，确保 `if phase == SessionPhase::Closed { ... }` 绝不误吞语句块 `{`。
3. **`ValueBlock` 语句与尾表达式边界（与 Rust 一致）**：
   - `FnBlock`（函数体）：只包含 `Stmt*`，不允许无分号尾表达式隐式返回（坚持显式 `return <expr>;`）；
   - `ValueBlock`（`if`/`match` 表达式分支）：逐项解析内部项——
     - 遇到 `let` / `for` / `break` / `continue` / `return`：按对应语句解析；
     - 遇到块引导表达式 `if` / `match`：先按 `parse_if_or_match` 解析至闭合 `}`，**绝不继续扫描紧随其后的二元/下标中缀运算符**（如跨行的 `-x` 或 `[1, 2]`）；随后若紧跟 `;` 则作为表达式语句消费 `;`，若紧跟 `}` 则作为该 `ValueBlock` 的尾表达式（`tail`），否则作为无分号块语句继续解析下一项！（若确需对 `if`/`match` 结果做中缀运算，统一加括号 `(if ...) - x`）；
     - 遇到其他表达式：解析 `lhs = parse_expr()`；若紧跟 `=` 则验证左值并解析为 `Stmt::Assign`；若紧跟 `;` 则作为 `Stmt::Expr`；若紧跟 `}` 则作为 `ValueBlock` 尾表达式 `tail`；其余情况报 `E_PARSE_EXPECTED`。
4. **`MatchArm` 尾逗号规则**：块体分支 `=> { ... }` 后逗号可选；非块表达式分支 `=> expr` 在未紧跟 `}` 时必须以 `,` 分隔，在紧邻闭合 `}` 前尾逗号可选（`match x { A => 1, B => 2 }` 合法）。

### 3.5 `match` 模式语法

```ebnf
Pattern          ::= "_"
                   | "true" | "false"
                   | ScalarBound ( "..=" ScalarBound )?              (* 统一整数/定点字面量与闭区间模式 *)
                   | IDENT                                           (* 变量绑定 *)
                   | IDENT "::" IDENT                                (* 枚举单元变体 *)
                   | IDENT "::" IDENT "(" PatternList? ")"           (* 枚举元组变体 *)
                   | IDENT "::" IDENT "{" StructPatFields? "}"       (* 枚举结构体变体 *)
                   | IDENT "{" StructPatFields? "}" ;                (* 结构体解构 *)

StructPatFields  ::= ".."
                   | StructPatField ( "," StructPatField )* ( "," ".." )? ","? ;
StructPatField   ::= IDENT ":" Pattern
                   | IDENT ;
```

> **或模式约束**：`P1 | P2` 两侧绑定的变量集合与对应类型必须完全一致，否则报 `E_PAT_OR_BINDING_MISMATCH`。

---

## 4. 静态类型系统与语义规范（`src/checker.rs`）

### 4.1 统一类型表示、命名空间、递归环与静态栈尺寸门禁

```rust
pub enum Ty {
    Unit,
    Bool,
    Str,
    Int { width: IntWidth, range: Option<(i128, i128)> },
    Fixed { unit_id: UnitId, scale: u8, range: Option<(i128, i128)> },
    Bps { min: i64, max: i64 },
    Struct(StructId),
    Enum(EnumId),
    Option(Box<Ty>),
    Result(Box<Ty>, Box<Ty>),
    Array(Box<Ty>, usize),
    Slice(Box<Ty>),
    FixedStr(usize),
    RingBuf(Box<Ty>, usize),
    Never,
}
```

- **命名空间与重名校验**：
  - `struct` / `enum` / `unit` 共享类型命名空间，重名报 `E_DUP_TYPE`，覆写内置类型名报 `E_RESERVED_TYPE_NAME`；
  - `struct` 或 `enum` 结构体变体声明中出现重复字段报 `E_DUP_FIELD`；同一 `enum` 内出现重复变体名报 `E_DUP_VARIANT`；**不同 `enum` 之间允许同名变体**（因必须限定写作 `OrderPhase::Closed` vs `SessionPhase::Closed`，零冲突）。
- **禁止无限尺寸递归类型**：对 `struct` / `enum` / `Option` / `Result` / `Array` / `RingBuf` 的直接与间接值包含关系执行三色 DFS（例如 `struct Node { next: Option<Node> }`、`struct A { xs: Array<A, 2> }` 均属无装箱递归），检测到环路即报 `E_RECURSIVE_TYPE`。
- **静态栈字节上限门禁（防 Windows 1MB 栈溢出）**：无环校验通过后自底向上估算每个值类型与定长容器的静态字节数（保守按字段对齐/枚举最大变体 + 8B tag 估算），规定单个值类型或容器总静态尺寸 **`<= 262_144` 字节（256 KB）**，超限报 `E_TYPE_TOO_LARGE`。

### 4.2 双向类型检查、精确位宽整数与算术语义

1. **全表达式双向定型 `check_expr(..., expected: Option<&Ty>)`**：
   - 期望类型自顶向下穿透：`let` 标注、`return` 返回值、赋值右侧 `lhs = rhs;`、函数/方法/Effect 实参、数组字面量 `[e0, ...]` 与 `[init; N]` 元素、`Option::Some(v)` / `Result::Ok(v)` / `Result::Err(e)` / 结构体与枚举构造字段、下标索引（固定传 `Some(&Ty::U64)`）、`if`/`match` 各分支、`for` 区间另一端、以及 `match` 模式。
   - **二元运算与 `match` 模式精化剥离铁律**：① 二元算术（`+ - * / %`）与比较运算向另一侧无后缀字面量传播期望类型时，**必须先剥离精化区间，仅传播基类型**（如 `x: I32<5..=10>` 时，`x + 1` 与 `x < 100` 向字面量传播基类型 `I32`，不误触发 `E_RANGE_VIOLATION`），二元算术结果类型亦退化为基类型；② `match` 被匹配值向各分支模式字面量/区间传播期望类型时，同样**必须剥离精化区间，仅传播基类型**（如 `x: U8<0..=5>` 匹配 `6 => 2` 时按基类型 `U8` 定型，将精化区间 `[0, 5]` 专用于穷尽与不可达分析，从而准确产出 `W_MATCH_UNREACHABLE_ARM` 而非误报 `E_RANGE_VIOLATION`）。
2. **原子有符号常量折叠（彻底修复 `i64::MIN` / `i8::MIN` / `i128::MIN` / 最小负定点）**：
   - 当 `UnaryOp::Neg` 直接包裹 `IntLit { raw, suffix }` 或 `DecLit { int_part, frac_part, suffix }` 时，**不得先对内层正字面量按 `[T::MIN, T::MAX]` 验界**，而是按安全无溢出规则合成有符号 `i128`（对 `IntLit`：`if raw == (1u128 << 127) { Some(i128::MIN) } else if raw < (1u128 << 127) { Some(-(raw as i128)) } else { None }`；对 `DecLit` 按 `i128` 缩放后取负）再一次性验界；
   - 对无符号后缀或期望无符号类型施加一元 `-`（如 `-1_u8`、`let z: U32 = -1;`）直接报 `E_INT_LITERAL_RANGE` 或 `E_TYPE_MISMATCH`。
3. **精确位宽与显式转换**：
   - 严格同位宽运算（`I8..I64`、`I128`、`U8..U64`，`Int` 为 `I64` 严格别名，`fn main() -> I64` 与 `fn main() -> Int` 等价）；
   - 无损扩宽 `Target::from(src)`：仅放行 `I8->I16/I32/I64/I128`、`I16->I32/I64/I128`、`I32->I64/I128`、`I64->I128`、`U8->U16/U32/U64/I16/I32/I64/I128`、`U16->U32/U64/I32/I64/I128`、`U32->U64/I64/I128`、`U64->I128` 及恒等转换；其余方向报 `E_LOSSY_CONVERSION`；
   - 检查转换 `Target::try_from(src) -> Option<Target>`：支持任意两个精确位宽整数（含 `I128`）安全互转。
4. **默认检查溢出与通用纯整数方法**：
   - 默认 `+ - * / %` 与一元 `-`：编译期拦截常量 `/ 0` 与 `% 0`（`E_DIV_BY_ZERO`）；运行期全量生成 `checked_*` 溢出/除零 trap（包含 `i64::MIN / -1`、`i64::MIN % -1`、`i128::MIN / -1`）；
   - 所有精确整数内置纯方法：`.checked_add(rhs) -> Option<T>`、`.checked_sub(rhs) -> Option<T>`、`.checked_mul(rhs) -> Option<T>`、`.checked_div(rhs) -> Option<T>`、`.saturating_add(rhs) -> T`、`.saturating_sub(rhs) -> T`、`.saturating_mul(rhs) -> T`、`.min(rhs) -> T`、`.max(rhs) -> T`、`.rem_euclid(rhs) -> T`；有符号整数（含 `I128`）额外提供 `.abs() -> Option<T>`、`.saturating_abs() -> T`。
   - *架构简洁性说明*：依托一等 `I128`（与 Step 2 `.jbc`、Step 3 Cranelift `types::I128`、Step 5 `QF_BV` 天然对齐），不再需要任何特设 `I64::checked_mul_div` / `I64::abs_diff_sat` 补丁函数，纯简律即可零失真、位级精确写出跨全 `i64` 定义域的三因子乘除与跨符号偏离基点计算。

### 4.3 `10^8` 定点量纲体系与广义精化规则

1. **单位声明与内置预声明**：`unit Name = Fixed<scale = S> [suffix tag];`（`0 <= S <= 12`，否则 `E_INVALID_FIXED_SCALE`；后缀全局唯一且不与 `i8..i128`、`u8..u64` 冲突，否则 `E_DUP_UNIT_SUFFIX`）；内置预声明 `Price (px)`、`Qty (qty)`、`Notional (nt)`（均 `scale = 8`）。
2. **十进制字面量与零值特例**：小数位 `> S` 报 `E_FIXED_PRECISION`，`i128` 缩放后超 `[i64::MIN, i64::MAX]` 报 `E_FIXED_OVERFLOW`；非零裸整数赋给或用于 `Fixed` 精化界值报 `E_FIXED_LITERAL_REQUIRED`；字面量 `0` 允许直接赋给或比较任意 `Fixed` 单位。
3. **定点量纲代数矩阵（全量 `i128` 中间计算 + 检查溢出）**：

| 表达式 | 结果类型 | 精确定义 |
| :--- | :--- | :--- |
| `U + U` / `U - U` / `-U` / `U % U` | `U` | `checked_add` / `checked_sub` / `checked_neg` / `checked_rem` |
| `U / U` | `I64` | `checked_div`（同量纲相除得无量纲整数倍，支撑 `(px / tick) * tick`） |
| `U * I64` / `I64 * U` / `U / I64` | `U` | `checked_mul` / `checked_div` |
| `U * Bps` / `Bps * U`（**对所有 `Fixed` 单位通用**） | `U` | `(u.raw as i128 * bps.raw as i128) / 10_000`（向零截断，检查 `i64` 范围） |
| `Price * Qty` / `Qty * Price` | `Notional` | `(px.raw as i128 * qty.raw as i128) / 10^8`（向零截断，检查 `i64` 范围） |

4. **全 `Fixed` 单位通用纯方法（零特定领域硬编码）**：
   - `U::from_raw(raw: I64) -> U`、`U::from_int(v: I64) -> Option<U>`；
   - `u.raw() -> I64`、`u.checked_add(rhs: U) -> Option<U>`、`u.checked_sub(rhs: U) -> Option<U>`、`u.saturating_add(rhs: U) -> U`、`u.saturating_sub(rhs: U) -> U`、`u.abs() -> Option<U>`、`u.saturating_abs() -> U`。
   - *架构说明*：`checked_notional`、`notional_saturating`（含负溢出饱和至 `i64::MIN`）、`abs_diff` 与 `deviation_bps` **均不硬编码进编译器**，而是用 `u.raw()` + `I128::from(...)` + `I64::try_from(...)` 直接在纯简律业务代码与 `T4-04` 对拍用例中 100% 位级等价实现，既保持内核极简、又令 `T4-04` 真正检验简律自身表达力！
5. **相等性与序比较严格分离**：
   - `==` / `!=`：支持全部同类型一等值类型与视图（`Unit`、`Bool`、`Str`、精确整数、`Fixed`、`Bps`、`struct`、`enum`、`Option`、`Result`、`Array`、`Slice`、`FixedStr`、`RingBuf`，其中 `RingBuf` 按逻辑 `0..len` FIFO 逐元素比较）；
   - `<` / `<=` / `>` / `>=`：**仅支持有序标量**（精确整数 `I8..U64`、同单位 `Fixed`、`Bps`），对其他类型报 `E_TYPE_MISMATCH`。
6. **广义精化与 `-Bps` 修复**：
   - 合法精化满足 `min <= max` 且界值落入基类型范围；子区间 `[fmin, fmax] ⊆ [min, max]` 合法，精化类型可无损退化为基类型；
   - 一元 `-` 作用于 `Bps<min..=max>` 或有符号精化整数时，在 `i128` 翻转得 `[-max, -min]`；若翻转后越出基类型范围（如 `min == i64::MIN`），报 `E_RANGE_OVERFLOW`。

### 4.4 `Option<T>`、`Result<T, E>`、`?`、纯上下文禁控与表达式 `if` / `match`

1. **`Option<T>` / `Result<T, E>` 最小纯方法**：
   - `Option<T>`：`.is_some() -> Bool`、`.is_none() -> Bool`、`.unwrap_or(default: T) -> T`；
   - `Result<T, E>`：`.is_ok() -> Bool`、`.is_err() -> Bool`。
2. **`?` 运算符与纯上下文控制流封禁**：
   - `?` 仅作用于 `Option<T>` / `Result<T, E>`（否则 `E_TRY_NON_RESULT`），要求所在函数返回类型严格匹配 `Option<U>` 或相同错误类型的 `Result<U, E>`（否则 `E_TRY_RETURN_MISMATCH`）；
   - 含 `ensures` 函数中，`?` 早返回在闭包体内退出并**强制经过 `ensures` 断言校验**；
   - 在 `requires`、`ensures`、`when` 守卫及状态机目标字段初始化表达式中，静态禁止 `?`（报 `E_TRY_FORBIDDEN_CONTEXT`）以及任何 `ValueBlock` 内的 `return` / `break` / `continue`（报 `E_FORBIDDEN_CONTROL_FLOW`）。
3. **`if` / `match` 分支合并与返回路径分析**：
   - 表达式位 `if` 缺 `else` 报 `E_IF_EXPR_MISSING_ELSE`；
   - 发散分支类型为 `Ty::Never`（`unify(Never, T) = T`）；非 `Never` 分支若存在外层期望类型则逐分支校验 `check_assignable`，无外层期望类型且同基类型不同精化区间时按**凸包区间 `[min(lmin, rmin), max(lmax, rmax)]`**（任一未精化则退化为基类型）合并；
   - `check_stmts` 中，若 `MatchStmt` 穷尽且所有分支均 `guaranteed_return`，或某语句表达式类型为 `Ty::Never`，均标记 `guaranteed_return = true`。
4. **`match` 穷尽与空枚举**：
   - 递归覆尽检查 `enum` / `Option` / `Result` / `Bool` / 精化整数区间合并（如 `0..=2 | 3..=5` 覆尽 `U8<0..=5>`）；漏盖报 `E_MATCH_NON_EXHAUSTIVE`，被前置分支完全覆盖报 `W_MATCH_UNREACHABLE_ARM`；
   - 空枚举 `enum Empty {}` 允许零分支 `match e {}`，静态判为穷尽且类型为 `Ty::Never`；
   - 模式解构缺字段无 `..` 报 `E_PAT_MISSING_FIELD`，未知字段报 `E_PAT_UNKNOWN_FIELD`，重复绑定报 `E_PAT_DUP_BINDING`。

### 4.5 零堆分配栈上容器、左值规则与非逃逸 `Slice<T>` 完备安全模型

| 容器 | 容量与构造 | 内置纯方法（全部 `uses []`、0 堆分配） |
| :--- | :--- | :--- |
| `Array<T, N>` | `1 <= N <= 65_536` 且总尺寸 `<= 256 KB`（否则 `E_INVALID_CAPACITY` / `E_TYPE_TOO_LARGE`）；字面量 `[e0, ...]` 或 `[init; N]` | `.len() -> U64`、`.get(i: U64) -> Option<T>`、`.set(i: U64, v: T) -> Bool`（`mut` 左值）、`arr[i]`（越界 trap）、`.as_slice() -> Slice<T>`、`.slice(start: U64, end: U64) -> Option<Slice<T>>` |
| `Slice<T>` | **仅由 `Array<T, N>` 或已有 `Slice<T>` 派生**（绝不由 `RingBuf` 产生） | `.len() -> U64`、`.is_empty() -> Bool`、`.get(i: U64) -> Option<T>`、`s[i]`（只读，越界 trap）、`.slice(start: U64, end: U64) -> Option<Slice<T>>` |
| `FixedStr<N>` | `1 <= N <= 4096`；`FixedStr<N>::empty()`、`FixedStr<N>::from_str(s: Str) -> Option<FixedStr<N>>`、`FixedStr<N>::from_ascii(bytes: Slice<U8>) -> Option<FixedStr<N>>`（校验 `len <= N` 且全字节 `<= 0x7F`） | `.len() -> U64`、`.cap() -> U64`、`.is_empty() -> Bool`、`.byte_at(i: U64) -> Option<U8>`、`.to_ascii_uppercase() -> FixedStr<N>`、`.eq_str(s: Str) -> Bool`、`==`/`!=`（同 `N`） |
| `RingBuf<T, N>` | `1 <= N <= 65_536` 且总尺寸 `<= 256 KB`；`RingBuf<T, N>::new()`（不支持 `rb[i]` 下标，统一用 `.get(i)`） | `.len() -> U64`、`.cap() -> U64`、`.is_empty() -> Bool`、`.is_full() -> Bool`、`.push_overwrite(v: T) -> Option<T>`、`.try_push(v: T) -> Bool`、`.pop_front() -> Option<T>`、`.get(i: U64) -> Option<T>`（0=最旧）、`.last() -> Option<T>`、`.clear() -> Unit`（修改方法仅限 `mut` 左值） |

**左值可变性与 `Slice<T>` 三重安全铁律（零 `'a` 生命周期、100% 通过 `rustc` 借用检查）**：
1. **左值路径与不可变视图隔离**：`AssignTarget` 及所有变更方法（`.set`、`RingBuf` 变更方法）的接收者必须是以 `let mut` 局部变量为根的合法左值（禁止临时右值如 `[1, 2].set(0, 9)`），且**访问路径中绝不可穿越 `Slice<T>`**（如 `let mut s: Slice<I32> = a.as_slice(); s[0] = 1;` 报 `E_ASSIGN_IMMUTABLE`；`s = b.as_slice();` 仅重绑 `s` 自身且须通过第 2 条作用域深度校验）。
2. **归纳禁逃逸与词法作用域深度双校验（`E_SLICE_ESCAPE`）**：
   - 定义递归谓词 `ty.contains_slice()`（递归穿透 `Option`、`Result`、`Array`、`RingBuf`、`struct`、`enum`）：凡满足 `ty.contains_slice()` 的任意类型**一律禁止**出现在函数返回类型、`struct`/`enum`/`state`/`event` 字段、容器元素类型及 `effect` 返回类型；
   - 在局部绑定、形参与表达式位中，仅允许**裸 `Slice<T>`** 与**单层 `Option<Slice<T>>`**（用于暂存 `.slice()` 结果，且内层 `T` 满足 `!T.contains_slice()`）；任何 `Result<Slice<T>, E>`、`Option<Option<Slice<T>>>` 等嵌套包装一律直接报 `E_SLICE_ESCAPE`；
   - 每个 `Slice<T>` / `Option<Slice<T>>` 表达式跟踪其底层根来源变量集合及各自词法作用域深度 `d_root`（`if`/`match` 多分支取所有非 `Never` 分支来源并集）；当绑定至局部 `let` 或赋值给外层 `let mut`（深度 `d_target`）时，必须满足 **`∀ root: d_root <= d_target`**，否则报 `E_SLICE_ESCAPE`（彻底堵死内层 `ValueBlock` 局部数组悬垂逃逸）。
3. **传递别名、循环回边活跃期与迭代冻结（`E_SLICE_ALIAS_MUTATION`）**：
   - 凡局部作用域内仍处于活跃期的 `Slice<T>` / `Option<Slice<T>>`（含子切片与字段路径 `holder.arr` 派生视图），其所有根变量均处于只读冻结态，禁止任何赋值或变更方法调用；
   - **循环回边活跃期延伸铁律**：若视图 `s` 定义在 `for` 循环外，且在循环体内任意位置被读取（即使文本位置位于修改原数组语句之前），`s` 的活跃期自动延伸覆盖该最外层 `for` 循环的完整循环体（直至闭合 `}`），彻底杜绝第 2 轮回跳读取触发 `rustc E0502`；
   - `for item in coll` 循环体执行期间，自动冻结 `coll` 的根变量，禁止在循环体内修改 `coll`（如 `for x in a { a.set(0, 9); }` 或 `for x in rb { rb.try_push(1); }`），否则报 `E_SLICE_ALIAS_MUTATION`。

### 4.6 有界 `for` 循环

- 范围遍历 `for i in start..end` / `for i in start..=end`：上下界须同精确整数位宽，进入前各求值一次，`start > end` 安全 0 次执行，闭区间 `..=` 完美覆盖 `U8::MAX` / `I64::MAX`；
- 容器遍历 `for item in coll`：支持 `Array<T, N>`、`Slice<T>`、`RingBuf<T, N>`（按 `0..len` FIFO 顺序）；循环变量支持 `_` 丢弃且强制不可变；
- `break` / `continue` 仅限 `for` 内（循环外报 `E_LOOP_CONTROL_OUTSIDE`）；`for` 整体永不计为 `guaranteed_return`。

---

## 5. 诊断码与多语言词表增量（`locales/{zh,en}.messages`）

新增诊断码全部 100% 成对登记至 `locales/zh.messages` 与 `locales/en.messages`：

| 诊断码 | 级别 | 触发场景 |
| :--- | :--- | :--- |
| `E_LEX_INVALID_NUMBER` | Error | 非法数字格式（`1__000`、`100_`、无 `_` 后缀 `42u32`、后缀含 `_` 如 `42_u32_bad`） |
| `E_LEX_FLOAT_FORBIDDEN` | Error | 出现无定点后缀的裸小数（如 `3.14`） |
| `E_DUP_TYPE` / `E_RESERVED_TYPE_NAME` | Error | 重复声明类型 / 覆写内置类型名 |
| `E_DUP_FIELD` / `E_DUP_VARIANT` | Error | 结构体或枚举变体声明重名字段 / 同枚举重名变体 |
| `E_RECURSIVE_TYPE` / `E_TYPE_TOO_LARGE` | Error | 无装箱递归类型环 / 静态栈尺寸超过 256 KB 上限 |
| `E_INVALID_FIXED_SCALE` / `E_DUP_UNIT_SUFFIX` | Error | `scale` 超出 `0..=12` / 单位后缀冲突 |
| `E_FIXED_PRECISION` / `E_FIXED_OVERFLOW` / `E_FIXED_LITERAL_REQUIRED` | Error | 定点小数位超 `scale` / 缩放超 `i64` / 非零裸整数赋给定点类型 |
| `E_INT_LITERAL_RANGE` / `E_RANGE_OVERFLOW` / `E_LOSSY_CONVERSION` | Error | 整数字面量超位宽 / 精化区间翻转溢出 / 有损 `from` 转换 |
| `E_INVALID_CAPACITY` | Error | 空数组 `[]` 或容器容量 `N` 越界（`Array`/`RingBuf`: `1..=65536`, `FixedStr`: `1..=4096`） |
| `E_SLICE_ESCAPE` / `E_SLICE_ALIAS_MUTATION` | Error | `Slice<T>` 位置或块作用域逃逸 / 活跃视图或 `for` 遍历期间修改源容器 |
| `E_ASSIGN_IMMUTABLE` / `E_INVALID_ASSIGN_TARGET` | Error | 修改非 `mut`/穿越 `Slice`/循环变量 / 赋值左侧非左值 |
| `E_IF_EXPR_MISSING_ELSE` / `E_MATCH_NON_EXHAUSTIVE` / `W_MATCH_UNREACHABLE_ARM` | Error / Warn | 表达式 `if` 缺 `else` / `match` 未穷尽 / `match` 不可达分支告警 |
| `E_PAT_UNKNOWN_FIELD` / `E_PAT_MISSING_FIELD` / `E_PAT_DUP_BINDING` / `E_PAT_OR_BINDING_MISMATCH` | Error | 模式字段/绑定错误与或模式两侧绑定不一致 |
| `E_TRY_NON_RESULT` / `E_TRY_RETURN_MISMATCH` / `E_TRY_FORBIDDEN_CONTEXT` / `E_FORBIDDEN_CONTROL_FLOW` | Error | `?` 误用及纯谓词/状态机表达式内禁用 `?`/`return`/`break`/`continue` |
| `E_TYPE_ANNOTATION_NEEDED` / `E_LOOP_CONTROL_OUTSIDE` | Error | 无法推导泛型构造类型参数 / `break`/`continue` 在循环外 |
| `E_STRUCT_MISSING_FIELD` / `E_STRUCT_EXTRA_FIELD` / `E_STRUCT_DUP_FIELD` | Error | 结构体或枚举结构体变体构造字段缺失、多余或重复 |
| `E_UNKNOWN_VARIANT` / `E_UNKNOWN_FIELD` / `E_UNKNOWN_METHOD` | Error | 引用不存在的枚举变体、字段或方法 |

---

## 6. 最小临时 Rust 后端与模块改造清单（`rustc -D warnings` + `#![forbid(unsafe_code)]` 零陷阱）

| 文件 | 改动职责与安全防线 |
| :--- | :--- |
| `src/lexer.rs` | 9 硬保留字 + 7 标点 Token、`u128` 整数字面量、`DIGIT ("_" DIGIT)*` 严格状态机、`DecLit` 后缀与裸浮点拦截 |
| `src/ast.rs` | `StructDecl`、`EnumDecl`、`UnitDecl`、泛型路径 `PathTypeArgs`、扩展 `TypeRef`/`Stmt`/`ExprKind`/`Pattern`、`BinaryOp::Rem` |
| `src/parser.rs` | 受限前瞻泛型路径解析、`ExprNoStruct` 双门控、`ValueBlock` 块尾消歧、`MatchArm` 尾逗号、`return;` 专属修复提示 |
| `src/checker.rs` | 双向定型 + 二元精化剥离、原子负字面量折叠、递归环与 256KB 栈尺寸估算、相等/序比较分离、完整 `match` 穷尽/不可达检查、`Slice` 作用域逃逸与别名冻结、纯上下文控流拦截 |
| `src/codegen.rs` | ① `emit_prelude` 豁免 `unused_variables, dead_code, unused_parens, unused_mut, unreachable_code, unreachable_patterns, non_snake_case, non_camel_case_types, clippy::all`；② 折叠 `T::MIN` 直接输出 `i128::MIN` / `i64::MIN`..`i8::MIN`（不经正数 `checked_neg`）；③ `JianRingBuf<T, N>` 采用 `[Option<T>; N]` + `std::array::from_fn(|_| None)` 并手写逻辑 FIFO `PartialEq/Eq`；④ `[init; N]` 生成 `std::array::from_fn(|_| __v.clone())`；⑤ 非 `Copy` 类型在读取/下标/状态机绑定/`ensures` 捕获处自动 `.clone()`；⑥ 泛型路径转译为 Rust turbofish `::<...>`；⑦ 精化类型无 `_` 穷尽 `match` 自动追加 `_ => unreachable!(...)`；⑧ 全部用户标识符做 Rust 关键字转义（`self`/`Self`/`super`/`crate`/`__jian_*` 转 `__jian_id_<name>`，其余用 `r#`） |
| `src/lib.rs` | `compile_to_rust_bin` 同步接受 `Int` 与无精化 `I64` 作为 `fn main()` 返回类型 |
| `src/lsp.rs` | 补齐 `Item::{Struct, Enum, Unit}` 的大纲/悬停/定义分支，并升级光标词法提取同时支持 `.` 与 `::` 限定路径 |
| `locales/{zh,en}.messages` | 100% 成对补齐第 5 节全部新诊断 Key 与双语修复建议 |
| `SKILL.md` / `docs/roadmap-to-1.0.md` | 同步 Step 1A 语法（显式标红 `-> Unit` 须写 `return ();`），并顺手将路线图内 `TiangZ v0.8.1` 引用刷新为 `v0.8.2` |

---

## 7. 测试用例完整设计规格（共 60 组 · 对齐 Step 1 L1 准出基线）

本规格共设计 **60 组**高覆盖、可证伪测试用例（1D 阶段将全量并入 `tests/ui/` L1 快照网）：

### T1 · 词法与语法解析测试（12 组）

| 编号 | 用例名 | 输入 / 操作 | 精确预期断言 |
| :--- | :--- | :--- | :--- |
| `T1-01` | `i64_min_i128_min_and_u64_max_lex_parse_e2e` | `-9223372036854775808_i64`、`-170141183460469231731687303715884105728_i128`、`18446744073709551615_u64`、`-128_i8`、`-32768_i16`、`-2147483648_i32` | 词法/类型/Rust `rustc -D warnings` 编译运行全通，运行期值精确等于对应 `MIN`/`MAX` |
| `T1-02` | `range_vs_decimal_lookahead` | `for i in 0..10`、`for j in 0..=255_u8`、`100.checked_add(1)`、`a < b` vs `FixedStr<8>::from_str("x")` | 无歧义切分 `..`、`..=`、`.`、`<` 与泛型路径 `<...>::` |
| `T1-03` | `bare_float_rejected` | `let x: Price = 3.14;` | 词法报 `E_LEX_FLOAT_FORBIDDEN` |
| `T1-04` | `no_underscore_suffix_rejected` | `let x: U32 = 42u32;`、`let y: Int = 100_;` | 词法报 `E_LEX_INVALID_NUMBER` |
| `T1-05` | `struct_lit_disambiguation` | `if a == b { return 1; }` 与 `if (Pt { x: 1, y: 2 }) == p { return 1; }` | 前者不为结构体字面量，后者加括号正确解析并实跑 |
| `T1-06` | `else_if_chain_stmt_and_expr` | 语句位与表达式位 3 级 `if / else if / else`，含 `ValueBlock` 块内 `if` 后紧跟下一行 `-x` | 均无歧义解析，块后 `-x` 绝不被误吞为二元减法 |
| `T1-07` | `postfix_chain_and_try` | `arr[0].field.method(x)?`、`FixedStr<8>::from_str("rb2705")?.len()` | 左结合后缀链与泛型路径调用正确解析与定型 |
| `T1-08` | `unit_context_keyword_suffix` | 同时声明 `unit Tick = Fixed<scale = 4> suffix tk;` 与 `struct S { suffix: I32, scale: I32 }` | 上下文词 `suffix`/`scale` 不阻塞字段或变量名 |
| `T1-09` | `enum_all_three_variant_kinds_and_empty` | 单元、元组、结构体变体 `enum` 声明/构造/`match`；跨枚举同名变体 `A::Closed` vs `B::Closed`；空枚举 `enum Empty {}` 零分支 `match e {}` | 全部合法通过且实跑正确，空枚举 `match` 定型为 `Never` |
| `T1-10` | `invalid_assign_target_rejected` | `(a + b) = 1;`、`foo() = 2;`、`[1_i32, 2_i32].set(0, 9);` | 分别报 `E_INVALID_ASSIGN_TARGET` / `E_ASSIGN_IMMUTABLE` |
| `T1-11` | `lex_u128_overflow_and_double_underscore` | 超 `u128::MAX` 数字、`1__000`、`42_u32_bad`、`Array<I32, 4_px>` | 超 `u128` 报 `E_LEX_INT_OVERFLOW`；双下划线/非法后缀报 `E_LEX_INVALID_NUMBER`；带后缀容量报 `E_PARSE_EXPECTED_INT` |
| `T1-12` | `enum_unit_variant_in_if_cond_and_wildcard_for` | `if phase == SessionPhase::Closed { ... }`、`for _ in 0..4 { ... }`、`let _: I32 = 1;`、`match x { A::One => 1, A::Two => 2 }`（末臂无逗号） | 解析与端到端运行全通过，零误吞 `{`、零 `_` 报错 |

### T2 · 类型、位宽、定点与精化正反例测试（17 组）

| 编号 | 用例名 | 输入 / 操作 | 精确预期断言 |
| :--- | :--- | :--- | :--- |
| `T2-01` | `exact_width_no_implicit_cast` | `I32 + I64`、`let x: U8 = 256;`、`let y: I8 = -129;`、`let z: U32 = -1;`、`-1_u8` | 分别报 `E_TYPE_MISMATCH` 与 `E_INT_LITERAL_RANGE` |
| `T2-02` | `lossless_from_vs_checked_try_from` | `I64::from(a_i32)` 成功；`I32::from(a_i64)` / `U32::from(a_i32)` 拒绝；`I32::try_from(max_i64)` 返回 `Option::None` | 有损 `from` 报 `E_LOSSY_CONVERSION`，`try_from` 端到端返回准确 `Some`/`None` |
| `T2-03` | `fixed_bare_nonzero_int_rejected` | `let p: Price = 3000;`、`Price<10..=100>` vs `let z: Price = 0;` + `p > 0` | 非零裸整数（赋值及精化界值）均报 `E_FIXED_LITERAL_REQUIRED`，`0` 合法 |
| `T2-04` | `fixed_precision_and_overflow` | `1.123456789_px`、`999999999999.0_px`、`unit Bad = Fixed<scale = 13>;` | 分别报 `E_FIXED_PRECISION`、`E_FIXED_OVERFLOW`、`E_INVALID_FIXED_SCALE` |
| `T2-05` | `fixed_dimensional_algebra` | `Price * Qty -> Notional`、`Notional * Bps -> Notional`、自定义 `UsdPrice * Bps -> UsdPrice`、`Price / Price -> I64`、`Price % Price -> Price`；拒绝 `Price + Qty` / `Price + Notional` | 合法组合精准缩放，跨量纲混算报 `E_TYPE_MISMATCH` |
| `T2-06` | `generalized_refinement_and_bps_neg` | `I32<1..=10>` 赋给 `I32<0..=20>`（过）/ `I32<2..=10>`（拒）；`-slip` 区间翻转；下界 `i64::MIN` 的 `Bps` 取负 | 子区间含/拒准确，`-Bps` 翻转正确，`i64::MIN` 取负报 `E_RANGE_OVERFLOW` |
| `T2-07` | `recursive_type_cycle_rejected` | 直接递归 `struct Node { next: Node }` 与互递归 `enum A { B(B) } struct B { a: A }` | 报 `E_RECURSIVE_TYPE` |
| `T2-08` | `reserved_and_dup_type_rejected` | `struct Price {}`、`struct Foo {} enum Foo {}`、`unit A = Fixed<scale = 8> suffix px;`、`unit B = Fixed<scale = 4> suffix u32;` | 分别报 `E_RESERVED_TYPE_NAME`、`E_DUP_TYPE`、`E_DUP_UNIT_SUFFIX` |
| `T2-09` | `checked_overflow_traps_at_runtime` | 实跑 `i64::MAX + 1`、`i64::MIN / -1`、`i64::MIN % -1`、`Price::from_raw(i64::MAX) + Price::from_raw(1)`；对照 `checked_add` 返回 `Option::None` | 默认运算触发运行期 trap 退出非零（零静默回绕），`checked_*` 安全返回 `Option::None` |
| `T2-10` | `try_operator_option_and_result` | 链式 `a()? + b()?`；`Option` `.is_some()`/`.unwrap_or(...)` 与 `Result` `.is_ok()`/`.is_err()` | 正常拆包与早返回实跑全绿 |
| `T2-11` | `try_operator_negative_cases` | 对 `I32` 用 `?`、`Option` 用于返回 `Result` 函数、错误类型 `E1 != E2`、`requires opt? == 1` | 分别报 `E_TRY_NON_RESULT`、`E_TRY_RETURN_MISMATCH`、`E_TRY_FORBIDDEN_CONTEXT` |
| `T2-12` | `div_and_rem_by_zero_rejected` | `x / 0`、`x % 0`、`px % 0_px`、`px / 0_px` | 编译期报 `E_DIV_BY_ZERO` |
| `T2-13` | `fixed_min_i64_literal_and_neg_notional_saturate_e2e` | 实跑 `-92233720368.54775808_px`（`raw() == i64::MIN`）与纯简律负大额 `notional_saturating`（精确饱和到 `i64::MIN`） | `rustc -D warnings` 实跑值位级精确匹配 `i64::MIN` |
| `T2-14` | `refined_var_arithmetic_and_branch_merge` | `x: I32<5..=10>` 执行 `x + 1`、`x < 100`、`let y: I32 = if c { a_1_5 } else { b_6_10 };`、及无预期类型下分支合并凸包 `I32<1..=10>` | 全部合法通过且实跑正确，不误报 `E_RANGE_VIOLATION` / `E_TYPE_MISMATCH` |
| `T2-15` | `struct_enum_decl_and_ctor_negative_diagnostics` | 声明重名字段/重名变体、构造缺/多/重复字段、未知变体/字段/方法、无上下文 `Option::None == Option::None`、对 `struct`/`enum`/`Bool`/`Str` 用 `<` | 分别精确命中 `E_DUP_FIELD`、`E_DUP_VARIANT`、`E_STRUCT_MISSING_FIELD`、`E_STRUCT_EXTRA_FIELD`、`E_STRUCT_DUP_FIELD`、`E_UNKNOWN_VARIANT`、`E_UNKNOWN_FIELD`、`E_UNKNOWN_METHOD`、`E_TYPE_ANNOTATION_NEEDED`、`E_TYPE_MISMATCH` |
| `T2-16` | `indirect_unboxed_recursive_types_rejected` | `struct Node { next: Option<Node> }`、`struct R { v: Result<R, Str> }`、`struct A { xs: Array<A, 2> }`、`struct B { rb: RingBuf<B, 2> }` | 4 种无装箱容器递归全部报 `E_RECURSIVE_TYPE` |
| `T2-17` | `try_ensures_violation_traps_and_forbidden_return` | ① 含 `ensures result == Result::Ok(1)` 函数内 `?` 早返 `Result::Err("e")` 实跑；② `requires`/`ensures`/`when`/状态字段初始化的 `if` 块中含 `return` 或 `break` | ① 运行期因 `ensures` 失败非零退出（证 `?` 不绕过 `ensures`）；② 静态报 `E_FORBIDDEN_CONTROL_FLOW` |

### T3 · 模式匹配、容器、非逃逸 `Slice` 与有界循环测试（16 组）

| 编号 | 用例名 | 输入 / 操作 | 精确预期断言 |
| :--- | :--- | :--- | :--- |
| `T3-01` | `match_exhaustiveness_enum_option_bool` | 漏枚举变体、漏 `Option::None`、嵌套 `Option::Some(true)` 漏 `false` | 全部报 `E_MATCH_NON_EXHAUSTIVE` 并标明缺失模式 |
| `T3-02` | `match_unreachable_arm_warning` | `_ => 0` 后继续写分支、`Option::Some(x)` 后再写 `Option::Some(1)`、`x: U8<0..=5>` 匹配 `0..=5 => 1, 6 => 2` | 全部准确发出 `W_MATCH_UNREACHABLE_ARM` 告警（`6 => 2` 绝不误报 `E_RANGE_VIOLATION`） |
| `T3-03` | `match_or_pattern_and_range_exhaustiveness` | `U8<0..=5>` 用 `0_u8..=2_u8 \| 3_u8..=5_u8 => ...` 无 `_` 覆尽；或模式两侧绑定不一致 `E::A(x) \| E::B => ...` | 前者无 `_` 通过且 `rustc -D warnings` 实跑通过，后者报 `E_PAT_OR_BINDING_MISMATCH` |
| `T3-04` | `match_struct_and_enum_field_patterns` | 缺字段无 `..`、未知字段、重复绑定 `Pair { a: x, b: x }`、带 `..` 部分解构 | 分别报 `E_PAT_MISSING_FIELD`/`E_PAT_UNKNOWN_FIELD`/`E_PAT_DUP_BINDING`，带 `..` 实跑通过 |
| `T3-05` | `if_expr_missing_else_and_never_unify` | `let x: I32 = if c { 1 };`（拒）；`let x: I32 = if c { 1 } else { return 0; };` 与全分支 `return` 的 `MatchStmt`（过） | 前者报 `E_IF_EXPR_MISSING_ELSE`，后两者通过并实跑正确 |
| `T3-06` | `slice_escape_rejected_everywhere` | 返回 `Slice<I32>`、返回 `Option<Slice<I32>>`、`struct S { s: Slice<I32> }`、`Array<Slice<I32>, 2>`、`effect E { fn f() -> Slice<U8>; }`、局部 `Result<Slice<I32>, Str>` 与 `Option<Option<Slice<I32>>>` | 全部 7 种位置与嵌套逃逸均由 `contains_slice()` 精确报 `E_SLICE_ESCAPE` |
| `T3-07` | `slice_alias_mutation_rejected` | `let mut a: Array<I32, 4> = [1,2,3,4]; let s: Slice<I32> = a.as_slice(); a.set(0, 9); let v: Option<I32> = s.get(0);` | 双向定型正确解析 `[1,2,3,4]` 为 `Array<I32, 4>`，随后精确报 `E_SLICE_ALIAS_MUTATION` |
| `T3-08` | `array_and_slice_e2e_bounds` | `[10_i32; 4]`、`.get(3)` 返回 `Some(10)`、`.get(4)` 返回 `None`、`.slice(1, 3)` 传参给 `fn sum(s: Slice<I32>)` | 编译运行全绿，越界安全返回 `None` |
| `T3-09` | `fixed_str_zero_alloc_and_ascii_ops` | `FixedStr<8>::from_str("rb2705")`（`len == 6`、`byte_at(0) == Some(114_u8)`）、`.to_ascii_uppercase().eq_str("RB2705")`、`from_ascii` 含 `0x80` 非 ASCII 返回 `None`、超长返回 `None` | 0 堆分配，全量边界返回准确结果 |
| `T3-10` | `ringbuf_fifo_overwrite_and_iter` | `RingBuf<I32, 3>::new()` 推入 `1,2,3,4,5`：第 4 次返回 `Some(1)`、第 5 次返回 `Some(2)`；`for x in rb` 顺序产出 `[3, 4, 5]`；`pop_front`/`last`/`clear` 正确 | 全量 FIFO 环形语义与边界精准通过 |
| `T3-11` | `bounded_for_max_bound_and_zero_trip` | `for i in 250_u8..=255_u8`（覆盖 `u8::MAX` 不溢出）、`for i in 5..3`（0 次执行）、`break`/`continue`、循环外 `break` | 边界不溢出、0 次安全跳过、循环外报 `E_LOOP_CONTROL_OUTSIDE` |
| `T3-12` | `for_return_analysis_and_mut_guard` | 仅 `for` 内有 `return` 而循环后无 `return`（报 `E_MISSING_RETURN`）；修改非 `mut` 变量或循环变量 `i`（报 `E_ASSIGN_IMMUTABLE`） | 控制流与不可变约束严格生效 |
| `T3-13` | `container_invalid_capacity_and_stack_size_cap` | 空数组 `[]`、`Array<I32, 0>`、`Array<I32, 70000>`、`FixedStr<0>`、`FixedStr<5000>`、`RingBuf<I32, 0>`；嵌套超 256KB `Array<FixedStr<4096>, 128>` | 前 6 项报 `E_INVALID_CAPACITY`，超 256KB 报 `E_TYPE_TOO_LARGE` |
| `T3-14` | `non_copy_containers_and_ensures_e2e` | `RingBuf<Str, 3>`、`RingBuf<CustomEnum, 3>`、`[CustomStruct { ... }; 4]`、跨回绕逻辑 `RingBuf == RingBuf`、含 `ensures` 非 `Copy` 形参经 `rustc -D warnings` 实跑 | `rustc -D warnings` 0 错误 0 警告，回绕前后同序列 `RingBuf` 判等为 `true` |
| `T3-15` | `slice_block_escape_immut_index_and_loop_mutation` | ① `if` 块内局部 `Array.as_slice()` 逃逸至外层 `let`；② `let mut s: Slice<I32> = a.as_slice(); s[0] = 1;`；③ `let sub: Option<Slice<I32>> = a.slice(0, 2); a[0] = 9;`；④ `holder.arr` 切片冻结 `holder`；⑤ `for x in a { a.set(0, 9); }` 与 `for x in rb { rb.try_push(1); }`；⑥ 循环外定义 `s = a.as_slice()`，循环体内先读 `s.get(i)` 后改 `a.set(0, 99)`（循环回边冲突） | ① 报 `E_SLICE_ESCAPE`；② 报 `E_ASSIGN_IMMUTABLE`；③④⑤⑥ 全部报 `E_SLICE_ALIAS_MUTATION` |
| `T3-16` | `rustc_deny_warnings_codegen_traps_e2e` | 将含 `W_MATCH_UNREACHABLE_ARM` 程序、含 `Never` 发散后语句、未修改 `let mut`、以及标识符/字段名为 `type`/`ref`/`self`/`super`/`crate` 的程序送入 `rustc -D warnings` 实跑 | `rustc -D warnings` 100% 编译运行全绿 |

### T4 · 真实 `quant_core` 定点与日历向量 100% 位级对拍测试（8 组 · 路线图硬准出门槛）

全部以**纯简律 `.jian`**编写（`uses []`、零堆分配、不依赖编译器硬编码金融方法），经 `jian compile` 生成 `#![forbid(unsafe_code)]` Rust 代码并在 `rustc -D warnings` 下编译运行，与 `d:\UGit\Rust\rust_quant\crates\quant-core` 逐位比对：

| 编号 | 对拍来源 | 精确验证向量 |
| :--- | :--- | :--- |
| `T4-01` | `fixed.rs::exact_decimal_no_float_drift` | `0.1_px + 0.2_px == 0.3_px`（raw `30_000_000`） |
| `T4-02` | `fixed.rs::tick_and_lot_alignment` | `tick = 0.001_px`：`4.123_px % tick == 0` 为真，`4.1235_px % tick == 0` 为假，`(4.1235_px / tick) * tick == 4.123_px`；`lot = 100_qty`：`300_qty % lot == 0` 为真，`150_qty % lot == 0` 为假 |
| `T4-03` | `fixed.rs::notional_large_value_without_overflow` | `100_000.00_px * 50.0_qty == 5_000_000.00_nt`（raw `500_000_000_000_000`，经 `i128` 缩放零溢出） |
| `T4-04` | `fixed.rs::extreme_deviation_bps_and_abs_diff_saturate` | **纯简律依托一等 `I128` 实现** `checked_notional`、`notional_saturating`、`abs_diff` 与 `deviation_bps`，逐位对拍：① 极端饱和 `Price::from_raw(1_000_000_000_000_000)` vs `Price::from_raw(1)`（`i64::MAX`）；② **跨符号大额不早饱和** `Price::from_raw(-5_000_000_000_000_000_000)` vs `Price::from_raw(6_000_000_000_000_000_000)`（精确 `18_333` bps）；③ **三因子单次缩放不丢精度** `0.00001_px * 0.0055_qty * 1000`（精确 raw `5_500`）；④ 负大额溢出饱和 `i64::MIN` 及 `i64::MAX` vs `i64::MIN` 饱和差值 `i64::MAX` |
| `T4-05` | `session_calendar.rs::civil_yyyymmdd_from_days` | 纯简律实现 Howard Hinnant `civil_yyyymmdd_from_days` 与 `decompose_bj`，对拍 `days = -1`（`19691231` 与负日 `rem_euclid(7)` 星期三）、`0`（`19700101`）、`2000-02-29`（闰年）、`2026-11-26`、`2026-12-31`、`2027-01-01` |
| `T4-06` | `session_calendar.rs::commodity_day_and_breaks_and_call_auction_exact_boundaries` | 纯简律 `struct` + `enum SessionPhase` + `match` 实现 `phase_at` 与 `is_connectable_at`，对拍 `rb2701` 在 `2026-11-26`（周四）全部 13 个秒级阶段边界与 6 个盘前连接窗口边界 |
| `T4-07` | `session_calendar.rs::overnight_sessions_and_weekend_and_monday_morning_boundaries` | 对拍 `rb2701` / `cu2701` / `ag2701` 跨零点夜盘阶段，以及 `current_continuous_start_ns`、`current_session_open_ns`（`00:30` 回指前日 `21:00`/`20:55`）与 `day_session_close_ns`（商品 `15:00` vs 国债 `15:15`） |
| `T4-08` | `session_calendar.rs::holidays_and_composite_schedule` | 纯简律 `FixedStr<16>`（`.to_ascii_uppercase()` + `from_ascii`）+ `Array<U32, 32>` 节假日表实现大小写/交易所后缀合约映射（`"ag2701"`、`"AU2702.SHFE"`、`"IH2701.CFFEX"`、`"T2703"`）、法定假日与取消夜盘，以及 `CompositeSessionSchedule::latest_due_day_close_ns` 跨周末宽限期全量对拍 |

### T5 · 既有回归、LSP 与多语言词表门禁（7 组）

| 编号 | 用例名 | 精确预期断言 |
| :--- | :--- | :--- |
| `T5-01` | `zh_and_en_catalogs_have_exact_key_parity` | 中英词表 Key 100% 一致，第 5 节全部新诊断码均无 `<missing-i18n-key>` |
| `T5-02` | `examples_hello_and_futures_order_e2e` | `hello.jian` 零改通过；迁移 `10^8` 定点后的 `futures_order.jian` 完整 `rustc -D warnings` 实跑全绿；`fn main() -> I64` 等价通过 |
| `T5-03` | `examples_bad_cases_regression` | `effect_leak.jian`、`typestate_bug.jian`、`unit_and_range.jian` 全量命中预期错误码与 JSON `fix_hint` |
| `T5-04` | `lsp_symbols_hover_and_colon_colon_definition` | 含 `struct`/`enum`/`unit`/`fn` 文档在 `jian lsp` 中正确推送诊断与大纲，并对 `SessionPhase::Closed` 与 `Price::from_raw` 的 `::` 符号精准返回悬停与跳转定义 |
| `T5-05` | `unit_fn_and_state_machine_with_new_types` | `fn log_only() -> Unit uses [Console]` 显式 `return ();` 通过，`return;` 给出补全 `()` 提示；状态机含 `Option<FixedStr<16>>`、`U32`、`Notional` 字段且重复读取 `state.field` 经 `rustc -D warnings` 实跑全绿 |
| `T5-06` | `clippy_and_forbid_unsafe_gate` | 编译器自身与全部生成 Rust 代码严格满足 `#![forbid(unsafe_code)]` 且 `cargo clippy --all-targets -- -D warnings` 0 警告 |
| `T5-07` | `zero_external_deps_preserved` | `Cargo.toml` 保持零外部依赖，全量测试套可在数秒内无网络离线完成 |

---

## 8. 评审记录与修订追踪

### 评审轮次 1（2026-12-24 · `Gemini Carbon (High)` 独立对抗评审）

- **初审裁决**：驳回修订（致命 6 项、要紧 8 项、增补测试 12 组、细枝末节 4 项）
- **全部问题逐条闭环记录**：
  - **C-01（已闭环）**：§3.4 补齐受限前瞻 `PathTypeArgs`（支持 `FixedStr<8>::from_str` / `RingBuf<I32, 3>::new`）与 `codegen` turbofish 转译；`ExprNoStruct` 同时门控枚举结构体变体 `Enum::Variant { ... }`。
  - **C-02（已闭环）**：§4.2.2 确立原子有符号常量折叠（`i128` 先合负号再验界）；§6 明确 `T::MIN` 直接生成 `i64::MIN`..`i8::MIN`（不经正数取负或 `checked_neg`）。
  - **C-03（已闭环）**：§6 锁定 `JianRingBuf` 为 `[Option<T>; N]` + `std::array::from_fn(|_| None)`、`[init; N]` 为 `std::array::from_fn(|_| __v.clone())`，非 `Copy` 类型在读取/下标/状态机/`ensures` 处自动 `.clone()`（0 `unsafe`、0 堆分配）。
  - **C-04（已闭环）**：§4.5 删除 `RingBuf` 切片来源；补齐词法作用域深度 `d_root <= d_target` 逃逸校验（防内层 `ValueBlock` 悬垂）、`Option<Slice<T>>` 规则，以及字段根变量/传递子切片/`for` 循环体冻结。
  - **C-05（已闭环）**：§4.2.1 升级全表达式双向定型，二元运算强制剥离精化区间传播基类型，无外层期望类型时 `if`/`match` 分支按同基类型凸包区间合并。
  - **C-06（已闭环）**：§3.4 锁定 `ValueBlock` 块尾消歧（`if`/`match` 后不吞跨行中缀符）与 `MatchArm` 尾逗号可选；§6 补全精化 `match` 自动 `unreachable!` 兜底与 `emit_prelude` 告警豁免清单。
  - **M-01 ～ M-08（全部闭环）**：修正 `DIGIT ("_" DIGIT)*` 严格数字状态机与 `_` 丢弃绑定（M-01）；分离 `==`/`!=` 与 `<`/`<=`/`>`/`>=` 并手写 `JianRingBuf` 逻辑 FIFO 相等性（M-02）；左值禁穿 `Slice` 且移除 `RingBuf` 下标矛盾（M-03）；纯谓词/状态机禁控流且连通 `MatchStmt`/`Never` 返回流（M-04）；补 `.saturating_mul`/`.min`/`.max`、`Option`/`Result` 最小纯方法、`FixedStr::from_ascii`/`.to_ascii_uppercase`、通用 `U * Bps` 与 `I64::checked_mul_div`/`abs_diff_sat`，移出领域硬编码方法（M-05）；增加 256KB 静态栈尺寸上限 `E_TYPE_TOO_LARGE`（M-06）；`main` 兼容 `I64` 与全量 Rust 关键字转义（M-07）；统一 `ScalarBound` 模式区间、补齐 `E_DUP_FIELD`/`E_DUP_VARIANT`/空枚举规则及 LSP `::` 支持（M-08）。
### 评审轮次 2（2026-12-24 · `Gemini Carbon (High)` 复核）

- **二审裁决**：**有条件通过**（第 1 轮全部 C-01..C-06、M-01..M-08、12 组测试及 4 项 Minor 确认实质闭环；新检出 3 项边界微调，修毕即可直接进入编码，无需三审）
- **全部 3 项复核意见已落入本 Rev.3 定稿**：
  - **R2-01（已闭环）**：将一等 `I128` 纳入 `ScalarIntType`（支持 `i128::MIN` 无溢出折叠与 `I128::from` / `I64::try_from`），删除特设的 `I64::checked_mul_div` 与 `I64::abs_diff_sat`，在 `T4-04` 补入跨符号大额 `deviation_bps`（`18_333` bps）与三因子小数乘数 `checked_notional`（raw `5_500`）位级对拍向量。
  - **R2-02（已闭环）**：§4.5 升级为递归谓词 `ty.contains_slice()` 归纳禁逃逸（拦截 `Result<Slice<T>, E>` 与 `Option<Option<Slice<T>>>`）并补齐 `for` 循环回边活跃期延伸规则，在 `T3-06` 与 `T3-15` 同步补入断言。
  - **R2-03（已闭环）**：§4.2.1 明确 `match` 被匹配值向模式字面量/区间传播期望类型时同样剥离精化区间，仅保留基类型，在 `T3-02` 补入 `U8<0..=5>` 匹配 `6 => 2` 产出 `W_MATCH_UNREACHABLE_ARM` 断言。

### 代码与测试实现独立评审闭环（2026-12-24 · `Gemini Carbon (High)` 四轮对抗性复审）

- **终审裁决**：**【通过】**（全量 `cargo clippy --all-targets -- -D warnings` 0 告警，`cargo test` 83/83 绿灯，`examples/futures_order.jian` 与 `examples/hello.jian` 全检通过）
- **四轮闭环摘要**：
  - **第 1 轮（3 Critical + 7 Major + 6 测试补强 + 5 Minor）**：全面修复值块语句位 `if` 尾表达式检查与未闭合 `else if` 诊断（`C-01`）；将 `Slice<T>` 活跃度升级为按唯一 `VarId` 遮蔽隔离、穿透 `match` 解构、`ValueBlock` 退出逃逸拦截与同级子表达式左到右借用冻结（`C-02`）；完成嵌套精化 `match` 自动兜底、`Fixed`/`Bps` 元组结构体模式直出与语句位 `Stmt::Match` 臂类型统一（`C-03`）；补齐双向算术/取负推导（`M-01`）、`match` 绑定保留精化区间（`M-02`）、严格 `PathTypeArgs` 校验（`M-03`）、记忆化 `O(V+E)` 对齐感知栈尺寸上限（`M-04`）、`codegen` 命名卫生与 `rustc -O` 下 `checked_rem_euclid` trap（`M-05`）、编译器本体 `#![forbid(unsafe_code)]`（`M-06`）、LSP 容错解析与限定跳转隔离（`M-07`），并将 `T4-07`/`T4-08` 对齐 `quant-core/src/session_calendar.rs` 宏观开盘与全部 22 个纯日盘品种前缀。
  - **第 2 轮（`R2-01` 闭环）**：引入函数级 `rebound_slice_roots` 重绑根累积表与单趟线性 `collect_outer_slice_rebind_sources_in_block` 预合入，补全外层 `let mut Slice` 在 `Stmt::Match`、`ValueBlock` 及 `for` 循环回边重绑的别名冻结。
  - **第 3～4 轮（`R3-01..R3-03` 闭环并正式签批通过）**：注入零 `unsafe` 的 `trait __JianArrayExt<T>` 保留 `Array.set` 的 Rust 两阶段借用（`R3-01`）；在 `check_active_slice_conflict`、`Stmt::Assign`（按 Rust 先右后左求值序）及可变方法后置复核处实时同步 `rebound_slice_roots`（`R3-02`）；收敛 `scan_rebind_expr` 仅沿可产生/透传 `Slice` 路径汇入借用源，消除下标数组循环误报（`R3-03`）。
