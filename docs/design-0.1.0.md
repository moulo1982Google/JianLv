# 简律 (Jian) v0.1.0 语言技术设计规范

> **版本状态**：v0.1.0（Phase 0 MVP 已实现基线）  
> **代码基线**：`jian` crate `0.1.0`（Rust Edition 2021，零第三方运行时与编译期依赖）  
> **规范原则**：本文档 100% 锚定 `src/*.rs`、`examples/*.jian` 与 `tests/compiler_e2e.rs` 的真实实现，严格区分 v0.1.0 已交付语义与尚未实现的后续演进能力。

---

## 1. 语言哲学与 AI-First 设计目标

### 1.1 核心问题域

在大模型（LLM）参与核心系统研发的工程范式下，传统通用编程语言暴露出两类结构性矛盾：

1. **表达自由度过高导致生成熵增与语义漂移**：同一业务逻辑存在十余种等价或近似语法糖（隐式返回、隐式类型推导、方法链、宏展开、隐式真值转换、通配符兜底 `_ =>`），放大了 AI 生成代码的分歧度与人类审计成本。
2. **领域不变量在类型层缺失，错误延迟到运行时爆发**：隐式 I/O 与时钟副作用渗透进热路径纯计算函数、价格与数量等不同金融量纲被裸整数/浮点数混算、订单生命周期中的状态专有字段（如 `order_sys_id`、`leaves_qty`）以可空字段平铺在单一结构体中、撤单被拒（`CancelRejected`）等边界事件被默认分支静默吞没。

### 1.2 与主流语言的定位对比

| 维度 | Python / TypeScript | Go | Rust | 简律 (Jian) v0.1.0 |
| :--- | :--- | :--- | :--- | :--- |
| **语法自由度** | 高（动态特性/多范式混写） | 低（工程风格统一，但缺乏代数类型约束） | 高（生命周期、宏、Trait 组合写法多样） | **极低（单一规范写法 Canonical Single-Style）** |
| **副作用控制** | 无编译期约束，任意函数可做 I/O | 无编译期约束，全局状态与 I/O 隐式调用 | 无语言级纯度约束，纯函数内可随意读时钟/网络 | **强制显式声明 `uses [...]`，传递性静态校验** |
| **状态机与字段隔离** | 字符串/枚举标记 + 可空属性，极易越权访问 | `struct` 零值平铺，编译期无法拦截非法状态字段 | 需手写 Enum/PhantomData，易因 `_ =>` 漏掉事件 | **一等公民 `state machine`，状态级字段隔离 + 笛卡尔积穷尽校验** |
| **金融量纲与值域** | 原生 `float`/`number` 易混算，无静态精度保障 | 需手工封装新类型，缺少内置量纲代数 | 可手写 Newtype，但缺少内置值域精化子类型检查 | **内置 `Price` / `Qty` / `Bps<min..=max>` 量纲代数与区间包含检查** |
| **契约语义** | 运行时 `assert` 或装饰器，不防副作用污染 | 手写 `if err` 检查 | `debug_assert!`/`assert!` 宏，不检验契约纯度 | **语言级 `requires` / `ensures`，编译期验纯度与类型 + 运行时断言** |
| **编译器诊断协议** | 面向人类阅读的自然语言报错与堆栈 | 面向终端的单行文本报错 | 详尽文本 + JSON，但错误空间庞大复杂 | **机器优先的精简 JSON 诊断（含 `expected`/`found`/`fix_hint`）** |

### 1.3 Jian 的五大设计支柱

1. **零歧义单一规范语法（Zero-Ambiguity Authoring）**：强制显式局部变量类型标注、强制 `uses [...]` 能力子句、强制显式 `return`、禁止隐式类型转换与状态机通配符兜底。
2. **显式能力与副作用系统（Explicit Capability / Effect System）**：将外部交互抽象为 `effect` 接口，所有函数必须在签名层声明副作用上界，`uses []` 提供数学意义上的无外部能力注入保证。
3. **一等公民 Typestate 状态机（First-Class Typestate State Machines）**：每个状态仅携带自身合法的业务字段；编译器对 `非终态 × 事件` 矩阵执行完备性静态验证，强制显式转移（`on`）或显式拒绝（`deny`）。
4. **金融量纲与精化值域类型（Dimensional & Refinement Types）**：原生区分 `Int`、`Price`、`Qty` 与 `Bps<min..=max>`，在编译期阻断跨量纲非法加减与基点越界。
5. **闭环机器可修复诊断与安全 Rust 后端**：零第三方依赖的编译器前端直接输出含修复建议的结构化 JSON，并将通过校验的程序降级为 `#![forbid(unsafe_code)]` 的零成本抽象 Rust 代码。

---

## 2. 词法规则、形式化语法 (EBNF) 与单一规范风格约束

### 2.1 词法规则（锚定 `src/lexer.rs`）

#### 2.1.1 源码编码与位置坐标 (`Span`)
- 源文件以 UTF-8 字符串读入。
- 每个 Token 携带 `Span { line, col, end_col }`，其中 `line` 与 `col` 均为 **1-based** 起始坐标，`end_col` 为同行半开区间右边界 `[col, end_col)`。

#### 2.1.2 空白符与注释
- **空白符**：空格 `' '`、水平制表符 `'\t'`、回车 `'\r'`、换行 `'\n'`（换行重置 `col = 1` 并递增 `line`）。
- **注释**：仅支持 `//` 单行注释（从 `//` 起忽略至行尾 `'\n'` 或 `EOF`）。v0.1.0 不支持 `/* ... */` 块注释。

#### 2.1.3 保留关键字（共 19 个）
```text
effect    fn        uses      requires  ensures
let       if        else      return    true
false     state     machine   initial   terminal
event     on        when      deny
```
> **注**：内置类型名（`Int`、`Bool`、`Str`、`Price`、`Qty`、`Bps`）、内置能力名（`Console`）及后置契约返回值标识符（`result`）在词法层均作为普通标识符 `Ident` 扫描，在语法分析或语义检查阶段按上下文识别；`state` 与 `event` 为保留关键字，但语法分析器专门允许 `state.<field>` 与 `event.<field>` 作为主表达式中的字段访问基对象。

#### 2.1.4 标识符与字面量
- **标识符 (`IDENT`)**：匹配 ASCII 正则 `[a-zA-Z_][a-zA-Z0-9_]*` 且不属于上述 19 个关键字。源码中出现非 ASCII 标识符或未知符号时触发 `E_LEX_UNEXPECTED_CHAR`。
- **整数字面量 (`INT_LIT`)**：以 ASCII 数字 `[0-9]` 开头，后接零或多个 `[0-9_]`（支持数字分隔下划线，如 `1_000_000`）。词法阶段剥离 `_` 后解析为非负 `i64`（范围 `0 ..= 9_223_372_036_854_775_807`），超出 `i64::MAX` 触发 `E_LEX_INT_OVERFLOW`。负号 `-` 独立扫描为 `TokenKind::Minus`（在 `Bps` 边界中由 `parse_signed_int` 组合，在表达式中作为一元负号 `UnaryOp::Neg` 解析）。不支持十六进制、二进制或浮点字面量。
- **布尔字面量**：关键字 `true` 与 `false`。
- **字符串字面量 (`STR_LIT`)**：双引号 `"..."` 包裹的**单行** UTF-8 字符串。遇到未闭合的换行符 `'\n'` 或 `EOF` 触发 `E_LEX_UNTERMINATED_STR`。仅支持以下 **5 种转义序列**：
  - `\n`（LF）、`\r`（CR）、`\t`（Tab）、`\"`（双引号）、`\\`（反斜杠）。
  - 任何其他 `\x` 转义序列均触发词法错误 `E_LEX_ESCAPE`。

#### 2.1.5 标点与运算符（共 26 个）
- **多字符符号（8 个）**：`..=`、`->`、`==`、`!=`、`<=`、`>=`、`&&`、`||`
- **单字符符号（18 个）**：`{`、`}`、`(`、`)`、`[`、`]`、`,`、`:`、`;`、`.`、`+`、`-`、`*`、`/`、`=`、`!`、`<`、`>`

---

### 2.2 v0.1.0 形式化语法 (EBNF，锚定 `src/parser.rs`)

```ebnf
Program          ::= Item* EOF ;

Item             ::= EffectDecl
                   | FnDecl
                   | StateMachineDecl ;

(* 1. 显式副作用能力声明 *)
EffectDecl       ::= "effect" IDENT "{" EffectMethod* "}" ;
EffectMethod     ::= "fn" IDENT Params "->" Type ";" ;

(* 2. 函数与契约声明 *)
FnDecl           ::= "fn" IDENT Params "->" Type UsesClause ContractClause* Block ;
Params           ::= "(" ( Param ( "," Param )* ","? )? ")" ;
Param            ::= IDENT ":" Type ;
UsesClause       ::= "uses" "[" ( IDENT ( "," IDENT )* ","? )? "]" ;
ContractClause   ::= "requires" Expr
                   | "ensures" Expr ;

(* 3. 类型引用 *)
Type             ::= "Int"
                   | "Bool"
                   | "Str"
                   | "Price"
                   | "Qty"
                   | "Bps" "<" SignedInt "..=" SignedInt ">" ;
SignedInt        ::= "-"? INT_LIT ;

(* 4. 语句与代码块 *)
Block            ::= "{" Stmt* "}" ;
Stmt             ::= LetStmt
                   | IfStmt
                   | ReturnStmt
                   | ExprStmt ;
LetStmt          ::= "let" IDENT ":" Type "=" Expr ";" ;
IfStmt           ::= "if" Expr Block ( "else" Block )? ;
ReturnStmt       ::= "return" Expr ";" ;
ExprStmt         ::= Expr ";" ;

(* 5. Typestate 状态机声明 *)
StateMachineDecl ::= "state" "machine" IDENT "{" SmItem* "}" ;
SmItem           ::= StateDecl
                   | EventDecl
                   | OnRule
                   | DenyRule ;
StateDecl        ::= "initial"? "terminal"? "state" IDENT FieldBlock ;
EventDecl        ::= "event" IDENT FieldBlock ;
FieldBlock       ::= "{" ( FieldDecl ( "," FieldDecl )* ","? )? "}" ;
FieldDecl        ::= IDENT ":" Type ;
OnRule           ::= "on" IDENT "+" IDENT ( "when" Expr )? "->" IDENT "{" FieldInits? "}" ;
FieldInits       ::= FieldInit ( "," FieldInit )* ","? ;
FieldInit        ::= IDENT ":" Expr ;
DenyRule         ::= "deny" IDENT "+" IDENT ";" ;

(* 6. 表达式（按优先级从低到高排列） *)
Expr             ::= OrExpr ;
OrExpr           ::= AndExpr ( "||" AndExpr )* ;
AndExpr          ::= CmpExpr ( "&&" CmpExpr )* ;
CmpExpr          ::= AddExpr ( ( "==" | "!=" | "<" | "<=" | ">" | ">=" ) AddExpr )* ;
AddExpr          ::= MulExpr ( ( "+" | "-" ) MulExpr )* ;
MulExpr          ::= UnaryExpr ( ( "*" | "/" ) UnaryExpr )* ;
UnaryExpr        ::= ( "-" | "!" ) UnaryExpr
                   | PrimaryExpr ;
PrimaryExpr      ::= INT_LIT
                   | "true"
                   | "false"
                   | STR_LIT
                   | ( "state" | "event" ) "." IDENT
                   | IDENT "." IDENT "(" CallArgs? ")"
                   | IDENT "." IDENT
                   | IDENT "(" CallArgs? ")"
                   | IDENT
                   | "(" Expr ")" ;
CallArgs         ::= Expr ( "," Expr )* ","? ;
```

> **运算符优先级与结合性汇总**（由高到低）：
> 1. 主表达式与后缀调用/成员访问：`字面量`、`(...)`、`f(...)`、`Effect.m(...)`、`state.f`、`event.f`
> 2. 一元前缀运算（右结合）：`-`、`!`
> 3. 乘除运算（左结合）：`*`、`/`
> 4. 加减运算（左结合）：`+`、`-`
> 5. 比较运算（左结合语法，结果为 `Bool`）：`==`、`!=`、`<`、`<=`、`>`、`>=`
> 6. 逻辑与（左结合，短路求值）：`&&`
> 7. 逻辑或（左结合，短路求值）：`||`

### 2.3 单一规范风格约束（Canonical Single-Style Constraints）

Jian 在语法与语义层刻意裁剪冗余表达，确保 AI 生成与人类审查拥有唯一规范形态：

1. **强制 `uses [...]` 子句**：函数签名若省略 `uses [...]`，语法分析器直接报错 `E_PARSE_MISSING_USES`；纯函数必须显式写作 `uses []`。
2. **强制局部变量类型标注**：`let` 语句必须写作 `let name: Type = expr;`，无局部类型推导，无未初始化声明。
3. **强制显式 `return`**：不支持类似 Rust 的尾部无分号表达式隐式返回；函数所有控制流路径必须以 `return expr;` 结束（`E_MISSING_RETURN`）。
4. **强制块结构分支**：`if` 条件无需圆括号，但分支体必须使用 `{ ... }`；`else` 后必须紧跟 `{ ... }` 块（不支持无花括号包裹的 `else if` 语法糖，级联分支需写为 `else { if ... { ... } }`）。
5. **无隐式真值与类型转换**：`if` 条件、契约表达式、状态机 `when` 守卫以及 `&&`/`||`/`!` 运算数必须严格为 `Bool` 类型。
6. **无通配符状态转移**：状态机不提供 `_` 通配事件或默认忽略规则，每个非终态对每个事件必须显式 `on` 或 `deny`。

---

## 3. 类型系统：基础类型、金融量纲类型与精化值域

### 3.1 内置类型体系 (`TypeRef`)

v0.1.0 内置 6 种核心类型，分为基础标量类型与金融领域量纲/精化类型两类：

| Jian 类型 | 类别 | Rust 目标表示 | 语义说明 |
| :--- | :--- | :--- | :--- |
| `Int` | 基础类型 | `i64` | 64 位有符号无量纲整数（计数、序列号、错误码、时间戳等） |
| `Bool` | 基础类型 | `bool` | 布尔值（`true` / `false`） |
| `Str` | 基础类型 | `String` | UTF-8 字符串（值语义，读取变量或字段时后端自动 `.clone()`） |
| `Price` | 金融量纲 Newtype | `#[repr(transparent)] pub struct Price(pub i64)` | 定点价格量纲（最小变动价位/定点整数表示，禁止与 `Qty`/`Int` 直接加减） |
| `Qty` | 金融量纲 Newtype | `#[repr(transparent)] pub struct Qty(pub i64)` | 定点数量/手数量纲（禁止与 `Price`/`Int` 直接加减） |
| `Bps<min..=max>` | 精化值域量纲类型 | `#[repr(transparent)] pub struct Bps(pub i64)` | 万分比基点类型（`1 bps = 1 / 10_000 = 0.01%`），附带编译期闭区间精化约束 `[min, max]` |

- **区间良构性校验 (`validate_type`)**：所有出现在函数参数/返回值、Effect 方法签名、`let` 绑定、状态字段与事件字段中的 `Bps<min..=max>` 均执行静态检查；若 `min > max`，触发 `E_INVALID_RANGE`。

### 3.2 赋值兼容性、字面量窄化与子区间包含规则 (`check_assignable`)

在 `let` 绑定、`return` 返回、函数实参传递、Effect 方法调用实参以及状态机目标状态字段初始化 5 类位置，编译器统一按以下规则判定源类型 `Found`（表达式 `expr`）是否可赋值给目标类型 `Expected`：

令 `const_int(expr)` 为编译期整常量提取函数：仅当 `expr` 为整数字面量 `IntLit(v)` 或递归一元取负 `-inner`（经 `i64::checked_neg` 不溢出）时返回 `Some(v)`，否则返回 `None`。

1. **同类型精确匹配**：`Expected == Found`（对 `Bps` 而言要求 `min` 与 `max` 完全一致）$\Rightarrow$ 允许。
2. **整常量字面量向 `Price` / `Qty` 注入**：`Expected ∈ {Price, Qty}`，`Found == Int`，且 `const_int(expr) == Some(v)` $\Rightarrow$ 允许（生成 `Price(v_i64)` 或 `Qty(v_i64)`）。注意：**非常量 `Int` 变量不可隐式赋给 `Price` 或 `Qty`**（触发 `E_TYPE_MISMATCH`）。
3. **整常量字面量向 `Bps<min..=max>` 精化注入**：`Expected == Bps<min..=max>`，`Found == Int`，且 `const_int(expr) == Some(v)`：
   - 若 `min <= v <= max` $\Rightarrow$ 允许（生成 `Bps(v_i64)`）；
   - 若 `v < min` 或 `v > max` $\Rightarrow$ 触发编译期值域越界错误 `E_RANGE_VIOLATION`。
   - 若 `expr` 为运行时 `Int` 表达式（`const_int(expr) == None`）$\Rightarrow$ 触发 `E_TYPE_MISMATCH`。
4. **`Bps` 精化子区间协变（Sub-range Subtyping）**：`Expected == Bps<min..=max>` 且 `Found == Bps<fmin..=fmax>`：
   - 当且仅当源区间被目标区间完全包含（`fmin >= min && fmax <= max`）时允许赋值；
   - 否则触发 `E_RANGE_VIOLATION`，并在 `fix_hint` 中给出最小外包区间 `Bps<min(min,fmin)..=max(max,fmax)>`。
5. **其余所有组合**：一律拒绝并触发 `E_TYPE_MISMATCH`。

### 3.3 精确算术、比较与逻辑运算矩阵

#### 3.3.1 一元运算
| 运算符 | 允许操作数类型 | 结果类型 | 生成 Rust 运行时语义 | 非法类型报错 |
| :--- | :--- | :--- | :--- | :--- |
| `-` (`Neg`) | `Int` | `Int` | `-x` (`i64` 取负) | `E_TYPE_MISMATCH` |
| `-` (`Neg`) | `Price` / `Qty` | `Price` / `Qty` | `Price(self.0.saturating_neg())` / `Qty(self.0.saturating_neg())` | `E_TYPE_MISMATCH`（含 `Bps`） |
| `!` (`Not`) | `Bool` | `Bool` | `!x` | `E_TYPE_MISMATCH` |

#### 3.3.2 二元算术运算（量纲代数）
| 运算符 | 左操作数 (`L`) | 右操作数 (`R`) | 结果类型 | 生成 Rust 运行时语义 |
| :--- | :--- | :--- | :--- | :--- |
| `+` / `-` | `Int` | `Int` | `Int` | `i64` 原生 `+` / `-` |
| `+` / `-` | `Price` | `Price` | `Price` | `saturating_add` / `saturating_sub` |
| `+` / `-` | `Qty` | `Qty` | `Qty` | `saturating_add` / `saturating_sub` |
| `*` | `Int` | `Int` | `Int` | `i64` 原生 `*` |
| `*` | `Price` / `Qty` | `Qty` / `Price` | `Price` | `Price::mul_qty`: `Price((px.0 as i128 * qty.0 as i128) as i64)`（128 位中间乘积） |
| `*` | `Price` / `Bps<..>` | `Bps<..>` / `Price` | `Price` | `Price::mul_bps`: `Price(((px.0 as i128 * bps.0 as i128) / 10_000) as i64)`（按万分比向零截断缩放） |
| `*` | `Price` / `Int` | `Int` / `Price` | `Price` | `Price::mul_int`: `Price(px.0.saturating_mul(k))` |
| `*` | `Qty` / `Int` | `Int` / `Qty` | `Qty` | `Qty::mul_int`: `Qty(qty.0.saturating_mul(k))` |
| `/` | `Int` | `Int` | `Int` | 编译期若 `const_int(R) == Some(0)` 报 `E_DIV_BY_ZERO`；运行时 `l / r` |
| `/` | `Price` | `Int` | `Price` | 编译期若 `const_int(R) == Some(0)` 报 `E_DIV_BY_ZERO`；运行时 `Price(px.0 / k)` |
| `/` | `Qty` | `Int` | `Qty` | 编译期若 `const_int(R) == Some(0)` 报 `E_DIV_BY_ZERO`；运行时 `Qty(qty.0 / k)` |

> **严格量纲隔离**：除上表列出的合法组合外，`Price + Qty`、`Price + Int`（即使加整字面量 `1`）、`Bps + Bps`、`Price * Price`、`Qty * Bps`、`Price / Price`、`Price / Qty`、`Str + Str` 等均在编译期触发 `E_TYPE_MISMATCH`。

#### 3.3.3 比较与逻辑运算
- **关系比较 (`==`, `!=`, `<`, `<=`, `>`, `>=`) $\rightarrow$ `Bool`**：当且仅当满足以下任一条件时合法（否则报 `E_TYPE_MISMATCH`）：
  1. 左右类型完全相同（`L == R`，涵盖 `Int`、`Bool`、`Str`、`Price`、`Qty` 及相同区间的 `Bps`）；
  2. 左右均为 `Bps` 类型（即使精化区间不同，如 `Bps<0..=100>` 与 `Bps<0..=1000>` 之间可直接比较）；
  3. **零值锚点比较特例 (`zero_cmp_ok`)**：一侧为 `Price`、`Qty` 或 `Bps<..>`，另一侧为编译期整常量 **`0`**（`const_int(expr) == Some(0)`，如 `requires px > 0`、`when state.leaves_qty >= 0`）。若与非零常量比较（如 `px > 100`），必须先通过具名类型绑定（`let min_px: Price = 100;`）赋予明确量纲后再比较。
- **布尔逻辑 (`&&`, `||`) $\rightarrow$ `Bool`**：左右操作数必须均为 `Bool`，否则报 `E_TYPE_MISMATCH`。

```jian
// 合法量纲运算与精化值域示例（摘自 examples/futures_order.jian）
fn calc_fee(notional: Price, fee_bps: Bps<0..=1000>) -> Price
    uses []
    requires notional >= 0
    ensures result >= 0
{
    return notional * fee_bps; // Price * Bps -> Price（自动 / 10_000）
}

fn net_cost(px: Price, qty: Qty) -> Price
    uses []
    requires px > 0
    requires qty > 0
{
    let notional: Price = px * qty;       // Price * Qty -> Price
    let fee: Price = calc_fee(notional, 5); // 字面量 5 静态验证落在 0..=1000
    return notional + fee;                // Price + Price -> Price
}
```

---

## 4. 显式能力与副作用系统 (`uses [...]`)

### 4.1 能力声明与内置 `Console`

外部非确定性输入与副作用（时钟、网络报单、日志输出、存储读写）统一通过顶层 `effect` 声明建模：

```jian
effect Clock {
    fn now_ns() -> Int;
}

effect BrokerIo {
    fn send_order(symbol: Str, qty: Qty) -> Bool;
}
```

- **内置 `Console` 能力**：编译器在全局符号表中预注册了内置 `Console` 能力，无需（也不允许，否则触发 `E_DUP_EFFECT`）在源码中重复声明 `effect Console`：
  - `Console.println(msg: Str) -> Int`
  - `Console.print(msg: Str) -> Int`
- **符号唯一性**：重复声明同名 `effect` 触发 `E_DUP_EFFECT`；同一 `effect` 内声明同名方法触发 `E_DUP_EFFECT_METHOD`。

### 4.2 直接检查与传递性传播规则

设当前求值上下文允许的能力集合为 $\mathcal{E}_{\text{allow}}$：

1. **函数签名验证**：对于 `fn f(...) -> Ret uses [E_1, ..., E_k]`，若任一 `E_i` 未在全局 `effects` 表中定义，触发 `E_UNKNOWN_EFFECT`；否则令函数体内的 $\mathcal{E}_{\text{allow}}(f) = \{E_1, \dots, E_k\}$。
2. **直接能力调用 (`Effect.method(args...)`)**：
   - 若 `Effect` 未定义 $\Rightarrow$ `E_UNKNOWN_EFFECT`；
   - 若 `Effect` $\notin \mathcal{E}_{\text{allow}}$ $\Rightarrow$ **`E_EFFECT_VIOLATION`**；
   - 若 `method` 不属于 `Effect` $\Rightarrow$ `E_UNKNOWN_EFFECT_METHOD`；
   - 校验实参个数（`E_ARG_COUNT`）及各实参赋值兼容性。
3. **函数调用传递性传播 (`callee(args...)`)**：
   - 编译器计算被调函数所需但当前上下文未授权的缺失能力差集：
     $$\Delta = \mathcal{E}_{\text{declared}}(\text{callee}) \setminus \mathcal{E}_{\text{allow}}(\text{caller})$$
   - 若 $\Delta \neq \emptyset$，按能力名称字典序排序后，对每个 $e \in \Delta$ 逐一报告 **`E_EFFECT_VIOLATION`**，并在 `fix_hint` 中提示将 `e` 加入调用方的 `uses [...]` 或移除该调用。
4. **强制纯上下文（$\mathcal{E}_{\text{allow}} = \emptyset$）**：
   - 声明为 `uses []` 的纯函数体；
   - **所有函数的 `requires` 与 `ensures` 契约表达式**（即使宿主函数自身声明了 `uses [Clock, BrokerIo]`，契约内部也严禁调用任何副作用！）；
   - **所有状态机的 `when` 守卫表达式与目标状态字段初始化表达式**（状态机转移在语义上必须是关于 `(state, event)` 的纯确定性函数）。

---

## 5. 一等公民 Typestate 状态机语义

### 5.1 状态分类与状态级字段隔离

`state machine <Name> { ... }` 将业务实体的生命周期状态与数据载荷绑定为代数和类型（Sum Type / Tagged Union）：

1. **三类状态修饰符**：
   - `initial state <S> { ... }`：初始状态。每个状态机**必须且只能声明 1 个** `initial state`，声明 0 个或多个均触发 `E_SM_INITIAL_STATE`。
   - `state <S> { ... }`：普通非终态中间状态。
   - `terminal state <S> { ... }`：吸收终态。
   - 同一状态禁止同时标记 `initial` 与 `terminal`（触发 `E_SM_INVALID_STATE_FLAGS`）。
2. **状态级字段隔离（Per-State Field Isolation）**：
   - 每个状态拥有独立的字段表；例如期货订单在 `PendingNew` 态仅有 `intent_seq: Int, qty: Qty`，尚无交易所分配的 `order_sys_id: Str`；进入 `Accepted` 态后才拥有 `order_sys_id: Str, leaves_qty: Qty`。
   - 在转移规则 `on FromState + Ev ... -> ToState { ... }` 内部：
     - `state.<field>` 仅允许访问 `FromState` 已声明的字段，越权访问其他状态的字段立即触发编译期错误 **`E_SM_UNKNOWN_FIELD`**；
     - `event.<field>` 仅允许访问事件 `Ev` 已声明的字段，访问不存在字段触发 **`E_SM_UNKNOWN_FIELD`**；
     - 在状态机转移规则之外（如普通 `fn` 函数体内）使用 `state.<field>` 或 `event.<field>` 触发 **`E_SM_SCOPE`**。
   - 构造目标状态 `ToState { f1: e1, ... }` 时：
     - 遗漏 `ToState` 的任一必需字段 $\Rightarrow$ **`E_SM_MISSING_FIELD`**；
     - 传入 `ToState` 不存在的字段 $\Rightarrow$ **`E_SM_EXTRA_FIELD`**；
     - 同一目标字段重复初始化 $\Rightarrow$ **`E_SM_DUP_FIELD`**。

### 5.2 守卫转移 (`when`)、显式拒绝 (`deny`) 与终态约束

- **条件守卫转移**：`on S + E when <guard> -> Next { ... }` 中，`<guard>` 必须是纯 `Bool` 表达式（非 `Bool` 触发 `E_TYPE_MISMATCH`）。同一 `(S, E)` 允许声明多条带 `when` 守卫的 `on` 规则（运行时按源码声明顺序依次求值），后可接至多一条无守卫 `on` 规则作为兜底。
- **显式拒绝**：`deny S + E;` 显式声明非终态 `S` 拒绝接收事件 `E`，运行时返回 `Err(<Name>Error::Denied { state: "S", event: "E" })`。
- **冲突检测 (`E_SM_DUPLICATE_TRANSITION`)**：
  - 同一 `(S, E)` 同时存在 `deny` 与 `on`（或重复 `deny`）$\Rightarrow$ 报错；
  - 同一 `(S, E)` 存在两条无守卫 `on` 规则 $\Rightarrow$ 报错。
- **终态吸收律 (`E_SM_TERMINAL_TRANSITION`)**：`terminal state` 自动拒绝一切后续事件（运行时统一返回 `Err(<Name>Error::TerminalState { state })`）；在源码中为 `terminal state` 编写任何出边 `on` 或多余的 `deny` 均触发编译期错误 `E_SM_TERMINAL_TRANSITION`。

### 5.3 完备性（Exhaustiveness）与可达性（Reachability）静态分析

1. **非终态 × 事件笛卡尔积完备性 (`E_SM_NON_EXHAUSTIVE`)**：
   设非终态集合为 $S_{\text{non-term}}$，事件集合为 $E$。编译器遍历所有 $(s, e) \in S_{\text{non-term}} \times E$：若某个二元组既无 `on` 规则也无 `deny` 规则（例如在 `PendingCancel` 态遗漏处理交易所撤单拒绝事件 `CancelRejected`），编译直接失败并报告 `E_SM_NON_EXHAUSTIVE`。
2. **初始态 BFS 图可达性分析 (`W_SM_UNREACHABLE_STATE`)**：
   当状态机存在唯一 `initial state` $s_0$ 时，编译器以所有 `on` 规则的有向边 $s_{\text{from}} \to s_{\text{to}}$ 构建邻接表，从 $s_0$ 执行广度优先搜索（BFS）。任何未被访问到的状态均生成编译期警告 `W_SM_UNREACHABLE_STATE`。

### 5.4 示例：`FuturesOrder` 状态机拓扑图

以下状态图精确对应 `examples/futures_order.jian` 中的期货订单生命周期（含部分成交自环与 `PendingCancel + CancelRejected -> Accepted` 撤单被拒回退）：

```mermaid
stateDiagram-v2
    [*] --> PendingNew
    PendingNew --> Accepted : BrokerAck
    PendingNew --> Rejected : BrokerReject
    PendingNew --> Canceled : CancelAck

    Accepted --> Accepted : Fill [fill_qty < leaves_qty]
    Accepted --> Filled : Fill [fill_qty >= leaves_qty]
    Accepted --> PendingCancel : RequestCancel
    Accepted --> Canceled : CancelAck

    PendingCancel --> Accepted : CancelRejected
    PendingCancel --> PendingCancel : Fill [fill_qty < leaves_qty]
    PendingCancel --> Filled : Fill [fill_qty >= leaves_qty]
    PendingCancel --> Canceled : CancelAck

    Filled --> [*]
    Canceled --> [*]
    Rejected --> [*]
```

---

## 6. 可执行契约语义 (`requires` / `ensures`)

函数签名可在 `uses [...]` 与函数体 `{ ... }` 之间声明任意数量的 `requires <Expr>`（前置条件）与 `ensures <Expr>`（后置条件），两者可按任意顺序穿插书写。

### 6.1 编译期静态语义（`src/checker.rs`）

1. **作用域规则**：
   - `requires` 表达式的作用域仅包含当前函数的形参表；在 `requires` 中引用 `result` 会触发 `E_UNKNOWN_IDENT`。
   - `ensures` 表达式的作用域包含当前函数的形参表，以及自动绑定为函数返回类型 `ret_ty` 的保留变量 `result`。
2. **纯度强制检验**：所有契约表达式均以空能力集（`pure_effects = ∅`）执行检查；契约中调用任何 `Effect.method` 或有副作用的函数均触发 `E_EFFECT_VIOLATION`。
3. **布尔类型检验**：求值类型不为 `Bool` 时触发 `E_CONTRACT_TYPE`。
4. **字面量不可满足性拦截**：若契约表达式直接为布尔字面量 `false`（`requires false` 或 `ensures false`），编译期触发 `E_CONTRACT_UNSAT`。

### 6.2 运行时降级语义（`src/codegen.rs`）

编译器将精化参数约束与函数契约降级为确定性运行时 `assert!`，且通过闭包包裹确保函数体内任何提前 `return` 分支均无法绕过后置契约：

1. **`Bps` 形参精化边界守卫**（位于函数入口最前端）：
   对每个类型为 `Bps<min..=max>` 的形参 `p`，自动插入运行时守卫（防止外部 Rust 宿主构造越界 `Bps` 传入）：
   ```rust
   assert!(p.raw() >= min && p.raw() <= max, "Jian refinement violated on fn_name.p: expected Bps<min..=max>");
   ```
2. **前置契约断言**：按声明顺序为第 `i` 条（0-based）`requires` 生成：
   ```rust
   assert!(<req_expr>, "Jian requires[i] violated in <fn_name>");
   ```
3. **后置契约与立即调用闭包（IIFE）拦截**：
   - 若函数无 `ensures` 子句，直接展开函数体语句；
   - 若函数包含至少一条 `ensures` 子句，整个函数体被包裹进立即执行闭包 `(|| { ... })()`，将所有 `return` 路径汇聚绑定到局部变量 `result` 后逐条校验 `ensures[i]`：
   ```rust
   let result: Price = (|| {
       return px.mul_qty(qty);
   })();
   assert!(((result) > (Price(0_i64))), "Jian ensures[0] violated in calc_notional");
   result
   ```

---

## 7. 编译器流水线、模块架构与诊断规范

### 7.1 编译器流水线与模块架构

`jian` v0.1.0 完全基于 Rust 标准库构建（`Cargo.toml` 中 `[dependencies]` 为空），共由 8 个源码模块组成：

```mermaid
flowchart LR
    Src["源码 (.jian)"] --> Lex["lexer::tokenize (src/lexer.rs)"]
    Lex -->|"Vec of Token"| Parse["parser::parse (src/parser.rs)"]
    Parse -->|"ast::Program (src/ast.rs)"| Check["checker::check_program (src/checker.rs)"]
    Lex -->|"词法错误"| Diag["Diagnostic / JSON (src/diag.rs)"]
    Parse -->|"语法错误 (含顶层同步恢复)"| Diag
    Check -->|"静态错误与警告"| Diag
    Check -->|"无 Error (允许 Warning)"| CG["codegen::generate_rust (src/codegen.rs)"]
    CG -->|"库模式"| OutRs["目标 Rust 源码 (.rs)"]
    CG -->|"compile_to_rust_bin (src/lib.rs)"| BinWrap["注入 __JianStdConsole + main()"]
    BinWrap --> Rustc["rustc -O 编译并执行 (src/main.rs)"]
```

| 模块路径 | 核心职责 |
| :--- | :--- |
| `src/i18n.rs` | 外置多语言诊断配置表引擎，内置加载 `locales/zh.messages` 与 `locales/en.messages`（默认 `zh`），支持 `--lang zh\|en`、`JIAN_LANG` 与 `--locale-file <path>` 运行时覆盖，附带中英 Key 100% 对齐单测。 |
| `src/diag.rs` | 定义 `Span`、`Severity`（`Error`/`Warning`）、基于 i18n Key 的 `Diagnostic` 结构、文本格式化 `format_text` 及手写零依赖 JSON 序列化器 `diagnostics_to_json_with_catalog`。 |
| `src/lexer.rs` | 单遍字节/UTF-8 词法扫描器，产出 `Vec<Token>` 或汇总全部词法错误（不因首个非法字符中断）。 |
| `src/ast.rs` | 定义不可变语法树节点：`Program`、`Item`（`Effect`/`Fn`/`StateMachine`）、`TypeRef`、`Stmt`、`Expr`、`TransitionRule` 等。 |
| `src/parser.rs` | 手写递归下降语法分析器；遇到顶层声明语法错误时通过 `sync_top_level()` 同步到下一个 `effect`/`fn`/`state`/`EOF`，单次运行可报告多个顶层语法错误。 |
| `src/checker.rs` | 两遍式静态语义检查器：**Pass 1 (`collect_sigs`)** 预注入 `Console` 并收集所有顶层 `effect`/`fn`/`state machine` 签名（因此函数支持前向调用与递归）；**Pass 2 (`check_items`)** 校验契约、控制流返回完备性、表达式类型/量纲/值域、副作用传递性与重复声明拦截，以及 Typestate 状态机。 |
| `src/codegen.rs` | Rust 代码生成器，输出携带 `#![forbid(unsafe_code)]` 的自包含 Rust 模块（含 `Price`/`Qty`/`Bps` 透明包装与 `Neg` 实现）。 |
| `src/lsp.rs` | 零依赖内置语言服务器（LSP over stdio JSON-RPC 2.0 `Content-Length` 帧），提供实时 UTF-16 诊断、悬停提示、大纲、跳转定义与点号补全。 |
| `src/lib.rs` | 编译器库门面，对外暴露 `check_source`、`compile_to_rust` 与 `compile_to_rust_bin`（负责校验 `main` 签名并包装可执行入口）。 |
| `src/main.rs` | CLI 命令行驱动程序，实现 `jian check`、`jian compile`、`jian run`、`jian lsp` 与 `-h`/`--help`/`-V`/`--version`。 |
| `editors/vscode/` | 零 `node_modules` 依赖的 VS Code 插件（TextMate 语法高亮、代码片段、LSP 客户端、`F5` 与 `launch.json` 运行启动器及离线 `.vsix` 打包脚本 `scripts/package-vsix.mjs`）。 |

### 7.2 完整诊断错误码与警告码总表（全量 50 项：49 Error + 1 Warning）

下表严格对应 `src/lexer.rs`、`src/parser.rs`、`src/checker.rs` 与 `src/lib.rs` 中出现的全部 50 个诊断码，无一遗漏：

#### 7.2.1 词法分析阶段 (`src/lexer.rs` — 4 项)
| 诊断码 | 级别 | 触发条件 | 附带扩展字段 |
| :--- | :--- | :--- | :--- |
| `E_LEX_ESCAPE` | `error` | 字符串字面量中出现 `\n`、`\r`、`\t`、`\"`、`\\` 以外的转义序列 | — |
| `E_LEX_UNTERMINATED_STR` | `error` | 字符串字面量在遇到换行符 `\n` 或文件末尾前未闭合 `"` | — |
| `E_LEX_INT_OVERFLOW` | `error` | 整数字面量（剥离 `_` 后）超出 `i64::MAX` (`9223372036854775807`) | — |
| `E_LEX_UNEXPECTED_CHAR` | `error` | 出现词法表之外的非法字符（如 `@`、`$`、非 ASCII 标识符字符等） | — |

#### 7.2.2 语法分析阶段 (`src/parser.rs` — 8 项)
| 诊断码 | 级别 | 触发条件 | 附带扩展字段 |
| :--- | :--- | :--- | :--- |
| `E_PARSE_EXPECTED` | `error` | 缺失期望的关键字、运算符或分隔符（如 `{`、`;`、`->`、`:`、`..=` 等） | `expected`, `found` |
| `E_PARSE_EXPECTED_IDENT` | `error` | 在需要标识符的位置（函数名、参数名、类型名、状态名、字段名等）遇到非标识符 Token | `expected`, `found` |
| `E_PARSE_TOP_LEVEL` | `error` | 顶层出现 `effect`、`fn`、`state machine` 之外的起始 Token | `expected`, `found` |
| `E_PARSE_EXPECTED_INT` | `error` | `Bps<min..=max>` 尖括号内的上下界不是整数字面量 | `expected`, `found` |
| `E_PARSE_UNKNOWN_TYPE` | `error` | 类型位置出现未知类型名（不属于 `Int`/`Bool`/`Str`/`Price`/`Qty`/`Bps`） | `expected`, `found` |
| `E_PARSE_MISSING_USES` | `error` | 函数返回类型后遗漏强制要求的 `uses [...]` 子句 | `symbol`, `fix_hint` |
| `E_PARSE_SM_ITEM` | `error` | `state machine { ... }` 块内出现 `state`/`initial`/`terminal`/`event`/`on`/`deny` 以外的项 | — |
| `E_PARSE_EXPR` | `error` | 在需要主表达式的位置遇到无法起始表达式的 Token | `expected`, `found` |

#### 7.2.3 静态语义、类型、能力、契约与状态机阶段 (`src/checker.rs` — 34 Error + 1 Warning)
| 诊断码 | 级别 | 触发条件 | 附带扩展字段 |
| :--- | :--- | :--- | :--- |
| `E_INVALID_RANGE` | `error` | `Bps<min..=max>` 类型声明中下界大于上界（`min > max`） | `fix_hint` |
| `E_DUP_EFFECT` | `error` | 重复声明同名 `effect`（包括重定义内置 `Console`） | `symbol` |
| `E_DUP_EFFECT_METHOD` | `error` | 同一 `effect` 内部重复声明同名方法 | — |
| `E_DUP_FN` | `error` | 重复声明同名顶层函数 `fn` | `symbol` |
| `E_DUP_SM` | `error` | 重复声明同名顶层状态机 `state machine` | `symbol` |
| `E_DUP_PARAM` | `error` | 同一函数形参列表中存在重名参数 | — |
| `E_UNKNOWN_EFFECT` | `error` | 函数 `uses [...]` 引用未声明的 `effect`，或表达式调用未声明的 `Effect.method(...)` | `symbol`, (`fix_hint` 仅 `uses` 处) |
| `E_DUP_USES_EFFECT` | `error` | 同一函数的 `uses [...]` 列表重复声明相同 `effect` | `symbol`, `fix_hint` |
| `E_UNKNOWN_EFFECT_METHOD` | `error` | 调用已存在 `effect`（含 `Console`）上未定义的方法名 | `symbol` |
| `E_EFFECT_VIOLATION` | `error` | 直接调用未在 `uses [...]` 声明的 `Effect.method`，或调用了拥有更多副作用的函数，或在契约/状态机纯上下文中触发副作用 | `symbol`, `expected`, `found`, `fix_hint` |
| `E_CONTRACT_TYPE` | `error` | `requires` 或 `ensures` 契约表达式求值结果不是 `Bool` | `expected`, `found` |
| `E_CONTRACT_UNSAT` | `error` | 契约直接写为 `requires false` 或 `ensures false`（静态恒假不可满足） | — |
| `E_MISSING_RETURN` | `error` | 函数并非所有控制流分支都保证执行 `return` 语句 | `symbol`, `fix_hint` |
| `E_TYPE_MISMATCH` | `error` | 赋值/返回/传参类型不匹配、`if` 条件或 `when` 守卫非 `Bool`、一元/二元算术量纲混算、非法跨类型比较、逻辑运算数非 `Bool` | `expected`, `found`（部分含 `symbol`, `fix_hint`） |
| `E_RANGE_VIOLATION` | `error` | 整常量字面量超出目标 `Bps<min..=max>` 范围，或源 `Bps<fmin..=fmax>` 未被目标 `Bps<min..=max>` 完全包含 | `symbol`, `expected`, `found`, `fix_hint` |
| `E_DIV_BY_ZERO` | `error` | 除法 `/` 的右操作数为编译期整常量 `0` | `fix_hint` |
| `E_UNKNOWN_IDENT` | `error` | 引用未定义的局部变量或形参（含在 `ensures` 之外引用 `result`） | `symbol` |
| `E_UNKNOWN_FN` | `error` | 调用未定义的顶层函数 `callee(...)` | `symbol` |
| `E_ARG_COUNT` | `error` | 函数调用或 `Effect.method(...)` 调用的实参个数与签名形参个数不符 | `symbol` |
| `E_UNKNOWN_FIELD_BASE` | `error` | 字段访问 `<base>.<field>` 的基对象既不是 `state` 也不是 `event` | — |
| `E_SM_SCOPE` | `error` | 在状态机 `on` 转移规则之外访问 `state.<field>` 或 `event.<field>` | — |
| `E_SM_UNKNOWN_FIELD` | `error` | 状态机转移中访问当前源状态不存在的 `state.<field>` 或当前事件不存在的 `event.<field>` | `symbol`, `expected`, `found`, (`fix_hint` 仅 `state`) |
| `E_SM_INVALID_STATE_FLAGS` | `error` | 同一状态同时标记为 `initial` 和 `terminal` | — |
| `E_SM_DUP_FIELD` | `error` | 状态声明、事件声明中存在重名字段，或 `on` 目标状态构造块中重复初始化同一字段 | — |
| `E_SM_DUP_STATE` | `error` | 同一状态机内重复声明同名状态 | — |
| `E_SM_INITIAL_STATE` | `error` | 状态机声明的 `initial state` 数量不等于 1（0 个或 $\ge 2$ 个） | `symbol`, `fix_hint` |
| `E_SM_DUP_EVENT` | `error` | 同一状态机内重复声明同名事件 | — |
| `E_SM_UNKNOWN_STATE` | `error` | `on` 规则的源状态/目标状态或 `deny` 规则的源状态未在状态机中声明 | `symbol`（仅 `on` 处） |
| `E_SM_UNKNOWN_EVENT` | `error` | `on` 或 `deny` 规则引用了状态机中未声明的事件名 | `symbol`（仅 `on` 处） |
| `E_SM_TERMINAL_TRANSITION` | `error` | 为 `terminal state` 编写了出边 `on` 转移或冗余的 `deny` 规则 | `symbol`（仅 `on` 处） |
| `E_SM_DUPLICATE_TRANSITION` | `error` | 同一 `(state, event)` 存在冲突或重复的 `on` / `deny` 规则 | — |
| `E_SM_EXTRA_FIELD` | `error` | `on` 转移目标状态初始化块包含了目标状态未声明的多余字段 | `symbol` |
| `E_SM_MISSING_FIELD` | `error` | `on` 转移目标状态初始化块遗漏了目标状态声明的必需字段 | `symbol`, `fix_hint` |
| `E_SM_NON_EXHAUSTIVE` | `error` | 某个非终态对某个已声明事件既无 `on` 转移也无 `deny` 拒绝规则 | `symbol`, `fix_hint` |
| `W_SM_UNREACHABLE_STATE` | `warning` | 从唯一 `initial state` 沿 `on` 转移有向边执行 BFS 无法到达该状态 | `symbol` |

#### 7.2.4 可执行入口包装阶段 (`src/lib.rs` `compile_to_rust_bin` — 3 项)
| 诊断码 | 级别 | 触发条件 | 附带扩展字段 |
| :--- | :--- | :--- | :--- |
| `E_NO_MAIN` | `error` | 执行 `jian run`（或调用 `compile_to_rust_bin`）时源码未定义 `fn main` | `fix_hint` |
| `E_INVALID_MAIN` | `error` | `fn main` 带有形参（非空参数表）或返回类型不是 `Int` | — |
| `E_UNSUPPORTED_MAIN_EFFECT` | `error` | `jian run` 模式下 `fn main` 的 `uses [...]` 声明了除内置 `Console` 以外的自定义能力 | — |

---

### 7.3 结构化 JSON 诊断 Schema（锚定 `src/diag.rs`）

通过 `--format json` 标志调用编译器时，标准输出始终打印单行合法的 UTF-8 JSON 对象，供 AI Agent 自动定位与闭环修复：

```json
{
  "ok": false,
  "diagnostics": [
    {
      "code": "E_SM_UNKNOWN_FIELD",
      "severity": "error",
      "file": "examples/bad_cases/typestate_bug.jian",
      "span": {
        "line": 19,
        "col": 23,
        "end_col": 28
      },
      "message": "typestate violation: state 'PendingNew' has no field 'order_sys_id'",
      "symbol": "PendingNew.order_sys_id",
      "expected": "one of [\"qty\"]",
      "found": "order_sys_id",
      "fix_hint": "only fields declared on state 'PendingNew' are accessible in this transition"
    }
  ]
}
```

#### Schema 字段契约
- **`ok`** (`boolean`, 必选)：当且仅当 `diagnostics` 数组中**不存在** `severity == "error"` 的项时为 `true`（仅含 `"warning"` 时 `ok` 仍为 `true`）。
- **`diagnostics`** (`array<Diagnostic>`, 必选)：按发现顺序排列的诊断项列表。
  - **`code`** (`string`, 必选)：表 7.2 中的稳定诊断码（`E_*` 或 `W_*`）。
  - **`severity`** (`"error" | "warning"`, 必选)：严重级别。
  - **`file`** (`string`, 必选)：传入编译器的源文件路径标识。
  - **`span`** (`object`, 必选)：`{ "line": usize, "col": usize, "end_col": usize }`，均为 1-based 整数。
  - **`message`** (`string`, 必选)：精确错误描述。
  - **`symbol`** (`string`, 可选)：关联的标识符、函数名或 `状态.字段` / `状态机.状态+事件` 路径；为 `None` 时**省略该键**（不输出 `null`）。
  - **`expected`** (`string`, 可选)：期望的类型、区间、能力声明或合法字段集合；为 `None` 时省略该键。
  - **`found`** (`string`, 可选)：实际发现的类型、字面量或 Token；为 `None` 时省略该键。
  - **`fix_hint`** (`string`, 可选)：可直接指导代码补丁生成的确定性修复建议；为 `None` 时省略该键。

---

## 8. Rust 代码生成后端与 CLI 参考

### 8.1 Rust 代码生成映射规范（锚定 `src/codegen.rs`）

编译器后端生成的每一份 `.rs` 文件均具备以下确定性结构：

1. **文件头安全契约与内置 Prelude**：
   - 顶层强制注入 `#![forbid(unsafe_code)]`，从根本上禁止任何 `unsafe` 块。
   - 注入 `#![allow(unused_variables, dead_code, unused_parens, clippy::all)]`，确保生成代码在宿主工程开启 `rustc -D warnings` 时零警告通过编译（`tests/compiler_e2e.rs` 已对此强制回归测试）。
   - 内置生成透明包装新类型 `Price(pub i64)`、`Qty(pub i64)`、`Bps(pub i64)`（均派生 `Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash` 并标注 `#[repr(transparent)]`）以及 `pub trait Console`。

2. **基于 Trait 的显式能力依赖注入（Capability Injection）**：
   - 每个 `effect E { fn m(a: T) -> R; }` 降级为 `pub trait E { fn m(&self, a: RustT) -> RustR; }`。
   - 每个函数 `fn foo(x: Price) -> Bool uses [Clock, BrokerIo]` 将所需能力按 `uses` 声明顺序前置转换为 `&dyn Trait` 引用参数 `__eff_<lowercase>`：
     ```rust
     pub fn submit_checked(
         __eff_clock: &dyn Clock,
         __eff_brokerio: &dyn BrokerIo,
         symbol: String,
         px: Price,
         qty: Qty,
         max_notional: Price,
     ) -> bool { ... }
     ```
   - 函数间调用自动按被调函数的 `uses` 列表顺序转发对应的 `__eff_*` 句柄；单元测试无需全局 Mock 框架，直接传入轻量级 `FakeClock` / `FakeBroker` 结构体引用即可实现 100% 确定性回放。
   - **入口函数重命名防冲突**：Jian 中的 `fn main` 统一生成为 `pub fn jian_main(...)`，避免与外部宿主 Rust 二进制的 `fn main()` 发生符号冲突。
   - **表达式语句防告警**：`Stmt::Expr` 统一生成为 `let _ = <expr>;`。

3. **Typestate 状态机代数类型与线性 `step` 引擎**：
   每个 `state machine <Name>` 生成三个公开枚举与一个核心实现块：
   - `pub enum <Name>State`：每个状态对应一个具名结构体变体 `<State> { <fields> }`；
   - `pub enum <Name>Event`：每个事件对应一个具名结构体变体 `<Event> { <fields> }`；
   - `pub enum <Name>Error`：包含三种结构化转移失败原因：
     - `Denied { state: &'static str, event: &'static str }`（命中 `deny` 规则）
     - `TerminalState { state: &'static str }`（当前已处于 `terminal state`）
     - `NoMatchingGuard { state: &'static str, event: &'static str }`（该状态与事件下的所有 `when` 守卫均求值为 `false` 且无兜底无守卫 `on` 规则）
   - `impl <Name>State`：
     - `pub fn is_terminal(&self) -> bool`：判断当前实例是否处于终态；
     - `pub fn step(self, event: <Name>Event) -> Result<Self, <Name>Error>`：**按值消耗 `self`**，对 `(self, event)` 执行穷尽模式匹配（原状态字段绑定为 `__s_<field>`，事件字段绑定为 `__e_<field>`），产出新状态实例或确定性错误枚举。

### 8.2 `jian run` 可执行包装机制（锚定 `src/lib.rs` 与 `src/main.rs`）

当执行 `jian run <file.jian>` 时：
1. 调用 `compile_to_rust_bin` 校验源码中必须存在签名为 `fn main() -> Int uses [...]`（零参数、返回 `Int`）的入口函数，且其 `uses` 列表仅可包含 `Console`（为空或 `[Console]`）。
2. 在生成的 Rust 模块末尾自动追加标准控制台实现 `__JianStdConsole`（将 `Console.println` / `Console.print` 桥接到 Rust `println!` / `print!` 并返回 `0`）以及真实入口：
   ```rust
   fn main() {
       let code = jian_main(&__JianStdConsole); // 若 uses [] 则为 jian_main()
       std::process::exit(code as i32);
   }
   ```
3. 在系统临时目录创建独立工作夹 `<temp_dir>/jian_run_<pid>/main.rs`，调用本机 `rustc -O` 编译为原生可执行文件后立即运行，执行完毕自动清理临时目录，并将子进程退出码原样透传给调用方操作系统。

### 8.3 CLI 命令行参考（锚定 `src/main.rs`）

```text
简律 (Jian) v0.1.0 — AI-First 编译器
用法:
  jian check [--lang zh|en] [--locale-file <配置表>] [--format json|text] <文件.jian>
  jian compile [--lang zh|en] [--locale-file <配置表>] [--format json|text] <文件.jian> [-o <输出.rs>]
  jian run [--lang zh|en] [--locale-file <配置表>] <文件.jian>
  jian lsp [--lang zh|en] [--locale-file <配置表>]
```

| 子命令 / 选项 | 支持选项 | 行为说明 |
| :--- | :--- | :--- |
| `jian check` | `--lang zh\|en`（默认 `zh`，可由 `JIAN_LANG` 覆写）、`--locale-file <配置表>`、`--format json\|text`（默认 `text`）、`-h`/`--help` | 仅执行词法、语法与全部静态语义检查。`text` 模式下无诊断时按所选语言表输出通过提示，有诊断时向 `stderr` 打印；`json` 模式下始终向 `stdout` 输出结构化诊断 JSON。 |
| `jian compile` | `--lang zh\|en`、`--locale-file <配置表>`、`--format json\|text`、`-o <out.rs>` / `--out <out.rs>` | 静态检查通过后生成 Rust 代码。指定 `-o`/`--out` 时写入目标文件；未指定 `-o` 时直接将生成的 Rust 源码打印至 `stdout`。 |
| `jian run` | `--lang zh\|en`、`--locale-file <配置表>`、`--format json\|text` | 校验并包装 `main` 入口，调用系统 `rustc -O` 编译并运行原生二进制。失败时按 `--format` 输出诊断；成功时透传子进程退出码。 |
| `jian lsp` | `--lang zh\|en`、`--locale-file <配置表>` | 启动零依赖内置 LSP 服务（`stdio` JSON-RPC 2.0 `Content-Length` 帧），为 VS Code 插件提供实时诊断、悬停文档、大纲、跳转定义与补全。 |
| `jian -h` / `--help` / `-V` / `--version` | — | 顶层直接打印帮助（`stderr`）或版本号 `jian 0.1.0`（`stdout`），均以退出码 `0` 正常退出。 |

- **进程退出码约定**：
  - `0`：`check` / `compile` 成功（含仅有 `Warning` 的情形）、`jian -h`/`--help`/`-V`/`--version` 正常输出、`jian lsp` 收到 `shutdown` 后收到 `exit`，或 `jian run` 目标程序返回 `0`；
  - `1`：源码存在编译期 `Error`、文件或配置表读写失败、`rustc` 编译/启动失败、`jian lsp` 未经 `shutdown` 直接收到 `exit`，或 `jian run` 子进程异常终止无退出码；
  - `2`：命令行参数错误（未传参数、未知子命令、未知 `-*` 选项、选项缺少参数值或未提供 `<file.jian>`）；
  - `code as i32`（任意退出码）：`jian run` 目标程序正常执行完毕时，原样透传 `fn main() -> Int` 返回的退出码（`std::process::exit(code as i32)`）。

---

## 9. v0.1.0 能力边界与当前局限（Honest Boundaries）

为给后续版本（v0.2.0 $\rightarrow$ v1.0.0）演进提供零歧义的工程基线，以下明确列出 **v0.1.0 尚未实现或存在边界限制** 的全部事项：

### 9.1 类型系统与数据结构边界
1. **无用户自定义复合类型与泛型容器**：尚未支持 `struct`、通用代数枚举 `enum`、元组、数组、切片、`Vec<T>`、`Map<K, V>`、`Option<T>` 或 `Result<T, E>`。在表达式中对 `state` 与 `event` 以外的任何标识符执行属性访问 `<ident>.<field>` 均会被 `checker.rs` 以 `E_UNKNOWN_FIELD_BASE` 拒绝。
2. **状态机尚未在 Jian 内部成为一等值类型**：`state machine Foo` 会生成 Rust 侧的 `FooState` / `FooEvent` 枚举供外部 Rust 驱动代码调用，但 Jian 自身的 `parse_type` 目前仅识别 6 种内置类型（`Int`/`Bool`/`Str`/`Price`/`Qty`/`Bps`），尚不能在 Jian 的 `fn` 参数、局部变量或返回值中直接声明 `order: FuturesOrder` 或在 Jian 函数内直接调用 `.step(...)`。
3. **无 `Unit` (`()`) 类型与自定义量纲声明**：所有函数与 Effect 方法均须带返回值（例如 `Console.println` 返回 `Int`）；尚不支持用户通过 `unit` 或 `type` 语法自定义新的量纲或自定义精化类型（目前精化值域仅限内置 `Bps<min..=max>`）。
4. **定点数溢出策略尚未完全统一且无显式精度元数据**：`Price` 与 `Qty` 的加减、取负及 `mul_int` 采用饱和算术（`saturating_*`），而 `mul_qty` 与 `mul_bps` 在 `i128` 中间计算后通过 `as i64` 截断回 64 位，`div_int` 则使用原生 `/`（若运行时传入除数变量 `0` 或 `i64::MIN / -1` 会触发 Rust panic）；此外 `Price`/`Qty` 尚未在类型参数中携带小数位刻度（Scale/Tick）元数据。
5. **负整数字面量与比较的语法细节限制**：
   - 词法层先按正 `i64` 解析数字再结合一元 `-`，故字面量 `-9223372036854775808`（`i64::MIN`）在词法阶段会因正数部分溢出 `i64::MAX` 触发 `E_LEX_INT_OVERFLOW`；
   - `Bps<min..=max>` 的编译期常量注入仅识别字面量 `N` 与 `-N`（不折叠 `2 + 3` 等常量算术表达式）；`codegen.rs` 已为 `Price`、`Qty` 与 `Bps` 统一实现 `std::ops::Neg`，支持负基点字面量（如 `-50`）编译执行；
   - `Price`、`Qty`、`Bps` 与无量纲整数字面量直接比较仅对常量 `0` 开放（如 `px > 0`），与非零阈值比较必须先绑定具名量纲变量。

### 9.2 控制流、可变性与模块系统边界
1. **纯不可变绑定与无循环语句**：`let` 绑定不可变（无 `let mut` 与重赋值语句 `x = expr;`，仅支持同名 `let` 变量遮蔽），且尚无 `while`、`for`、`loop` 循环与 `match` 模式匹配语句。
2. **单文件编译单元与极简内置库**：尚无 `mod`、`import`/`use`、`pub` 可见性控制及跨文件符号解析；内置标准能力仅有 `Console`（无内置字符串拼接/格式化插值、`abs`/`min`/`max` 数学原语或文件/网络标准库）；`jian run` 暂不支持自动装配自定义 Effect（触发 `E_UNSUPPORTED_MAIN_EFFECT`）。

### 9.3 形式化验证深度与工具链边界
1. **契约与精化类型尚无 SMT 符号证明器支撑**：`requires` 与 `ensures` 在编译期仅拦截字面量恒假（`false` -> `E_CONTRACT_UNSAT`），尚未引入区间抽象解释或 SMT 求解器证明算术蕴含关系，复杂契约依赖运行时 `assert!` 保障。
2. **`when` 守卫完备性尚未静态证明**：当同一 `(State, Event)` 使用多条 `when` 守卫分支时，编译器尚不静态证明守卫条件的逻辑析取永真性或互斥性，而是依靠运行时 `Err(<Name>Error::NoMatchingGuard)` 安全兜底；同一 `(State, Event)` 混写无守卫 `on` 与带 `when` 守卫 `on` 已在 `v0.1.0` 静态拦截（`E_SM_DUPLICATE_TRANSITION`）。
3. **后端与调试映射**：`v0.1.0` 已提前内置初版 `jian lsp` 与本地 VS Code `.vsix` 插件（含语法高亮、实时诊断与 `F5` 运行启动器），但 `jian run` 仍依赖宿主 `rustc`，尚无纯 Rust `jian-vm` 字节码引擎、Cranelift JIT、增量编译缓存、DAP 源码断点调试或 `jian fmt` 自动格式化工具（详见 `docs/roadmap-to-1.0.md` Rev.4）。
