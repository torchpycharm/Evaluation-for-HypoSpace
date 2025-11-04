import argparse
import re
from pathlib import Path
from typing import List, Dict, Set, Tuple, Optional, Any
import json
import numpy as np
from itertools import product, combinations
from datetime import datetime
import sympy as sp
from sympy import symbols, Not, And, Or, Xor, to_cnf, evaluate
from sympy.logic.boolalg import BooleanTrue, BooleanFalse
import sys
import yaml
import random
import ast
from textwrap import dedent
from collections import Counter
from scipy import stats
import traceback

# -------------------------- 1. 补充未定义常量（原代码缺失）--------------------------
IDEMPOTENT_OPS = {'AND', 'OR'}  # 幂等性运算符（x OP x = x）
COMMUTATIVE_OPS = {'AND', 'OR', 'XOR', 'NOR'}  # 交换性运算符（x OP y = y OP x）


# -------------------------- 2. 定义辅助函数（确保类调用前已定义）--------------------------
def _is_leaf(expr: sp.Expr) -> bool:
    """判断SymPy表达式是否为叶子节点（变量/布尔常量）"""
    return isinstance(expr, (sp.Symbol, BooleanTrue, BooleanFalse))


def _op_name(expr: sp.Expr) -> str:
    """获取SymPy布尔表达式的运算符名称"""
    if isinstance(expr, Not):
        return "NOT"
    elif isinstance(expr, And):
        return "AND"
    elif isinstance(expr, Or):
        return "OR"
    elif isinstance(expr, Xor):
        return "XOR"
    elif isinstance(expr, Not) and isinstance(expr.args[0], Or):
        return "NOR"
    raise ValueError(f"未知运算符类型: {type(expr)}")


def _contains_constant(expr: sp.Expr) -> bool:
    """判断表达式是否包含布尔常量（True/False）"""
    if expr in (BooleanTrue(), BooleanFalse()):
        return True
    return any(_contains_constant(arg) for arg in getattr(expr, "args", ()))


def mechanistic_key_sympy(
    expr: sp.Expr,
    *,
    apply_commutativity: bool = True,
    apply_idempotence_and_or: bool = True,
    flatten_associativity: bool = True
) -> Tuple:
    """基于生物学对称性规范化表达式，生成唯一标识"""
    def to_tuple(e: sp.Expr) -> Tuple:
        if _is_leaf(e):
            if isinstance(e, sp.Symbol):
                return ("VAR", str(e))
            return ("CONST", bool(e))
        
        name = _op_name(e)
        if name == "NOT":
            return ("NOT", to_tuple(e.args[0]))
        
        if name == "NOR":
            or_node = e.args[0]
            kids = [to_tuple(arg) for arg in or_node.args]
            if apply_commutativity:
                kids = sorted(kids)
            return ("NOR", tuple(kids))
        
        kids = [to_tuple(arg) for arg in e.args]
        # 结合性展开
        if flatten_associativity and name in (IDEMPOTENT_OPS | {"XOR"}):
            flat = []
            for k in kids:
                if isinstance(k, tuple) and k and k[0] == name:
                    flat.extend(k[1:])
                else:
                    flat.append(k)
            kids = flat
        # 交换性排序
        if apply_commutativity and name in COMMUTATIVE_OPS:
            kids = sorted(kids)
        # 幂等性去重
        if apply_idempotence_and_or and name in IDEMPOTENT_OPS:
            uniq = []
            for k in kids:
                if not uniq or uniq[-1] != k:
                    uniq.append(k)
            kids = uniq
        return (name, tuple(kids))
    return to_tuple(expr)


# -------------------------- 3. 修复 BooleanObservation 类（语法错误）--------------------------
class BooleanObservation:  # 原代码误写为 Boolean0bservation（数字0→字母O）
    def __init__(self, inputs: Dict[str, bool], output: bool):  # 原代码误写为 _init_（少1个下划线）
        self.inputs = inputs
        self.output = output

    @classmethod
    def from_string(cls, obs_str: str) -> 'BooleanObservation':
        """从"x=0,y=0->0"格式解析观察结果"""
        parts = obs_str.split('->')
        if len(parts) != 2:
            raise ValueError(f"无效的观察格式:{obs_str}")
        inputs_part = parts[0].strip()  # 原代码误写为 parts[θ]（θ→0）
        output_part = parts[1].strip()
        inputs = {}
        for var_val in inputs_part.split(','):
            var, val = var_val.strip().split('=')
            inputs[var.strip()] = bool(int(val.strip()))
        output = bool(int(output_part.strip()))
        return cls(inputs, output)


# -------------------------- 4. 修复 BooleanExpression 类（定义顺序+缩进错误）--------------------------
class BooleanExpression:
    """Represents a Boolean expression with its symbolic formula."""
    def __init__(self, formula: str, variables: List[str], operators: Set[str]):
        self.formula = formula
        self.variables = sorted(variables)
        self.operators = operators
        self.sympy_expr = self._parse_formula(formula)
        self.truth_table = self._compute_truth_table()

    def _parse_formula(self, formula: str):
        """Parse to SymPy without auto-simplification."""
        var_symbols = {v: symbols(v) for v in self.variables}
        # 处理 NOR 格式
        def _nor_repl(m):
            inner = m.group(1)
            parts = [p.strip() for p in inner.split(',')]
            return "~(" + " | ".join(parts) + ")"
        formula = re.sub(r'\bNOR\s*\(([^)]*)\)', _nor_repl, formula, flags=re.IGNORECASE)
        parsed = (formula
                  .replace('AND', '&')
                  .replace('OR', '|')
                  .replace('NOT', '~')
                  .replace('XOR', '^'))
        try:
            with evaluate(False):
                expr = sp.sympify(parsed, locals=var_symbols, evaluate=False)
            return expr
        except Exception:
            return None

    def _compute_truth_table(self) -> Dict[Tuple[int, ...], int]:
        """计算真值表"""
        truth_table = {}
        if self.sympy_expr is None:
            return truth_table
        syms = [symbols(v) for v in self.variables]
        for values in product([0, 1], repeat=len(self.variables)):
            subs = {s: val for s, val in zip(syms, values)}
            try:
                res = self.sympy_expr.subs(subs)
                res = int(bool(res))
            except Exception:
                res = 0
            truth_table[values] = res
        return truth_table

    def evaluate(self, inputs: Dict[str, int]) -> int:
        """从真值表查询结果"""
        values = tuple(inputs[var] for var in self.variables)
        return self.truth_table.get(values, 0)

    def to_string(self) -> str:
        return self.formula

    def get_canonical_form(self) -> str:
        """获取合取范式（仅展示用）"""
        if self.sympy_expr is not None:
            try:
                return str(to_cnf(self.sympy_expr, simplify=False))
            except Exception:
                pass
        return self.formula

    def mechanistic_key(
        self,
        *,
        apply_commutativity: bool = True,
        apply_idempotence_and_or: bool = True,
        flatten_associativity: bool = True
    ) -> Tuple:
        return mechanistic_key_sympy(
            self.sympy_expr,
            apply_commutativity=apply_commutativity,
            apply_idempotence_and_or=apply_idempotence_and_or,
            flatten_associativity=flatten_associativity
        )

    def __eq__(self, other) -> bool:
        if not isinstance(other, BooleanExpression):
            return False
        return self.truth_table == other.truth_table

    def __hash__(self) -> int:
        return hash(tuple(sorted(self.truth_table.items())))

    # 修复：原代码中该静态方法缩进错误，且调用未定义的 BooleanExpression
    @staticmethod
    def generate_all_expressions(
        variables: List[str],
        operators: Set[str],
        max_depth: int,
        mechanistic_opts: Dict[str, Any]
    ) -> List['BooleanExpression']:
        var_symbols = {v: symbols(v) for v in variables}

        def rec(depth: int) -> List[sp.Expr]:
            if depth == 0:
                return list(var_symbols.values())
            prev = rec(depth - 1)
            exprs = list(prev)  # 包含浅层表达式
            with evaluate(False):
                if 'NOT' in operators:
                    exprs += [Not(e, evaluate=False) for e in prev]
                if 'AND' in operators:
                    exprs += [And(a, b, evaluate=False) for a in prev for b in prev]
                if 'OR' in operators:
                    exprs += [Or(a, b, evaluate=False) for a in prev for b in prev]
                if 'XOR' in operators:
                    exprs += [Xor(a, b, evaluate=False) for a in prev for b in prev]
                if 'NOR' in operators:
                    exprs += [Not(Or(a, b, evaluate=False), evaluate=False) for a in prev for b in prev]
            return exprs

        sym_exprs = rec(max_depth)
        seen_keys: Set[Tuple] = set()
        results: List['BooleanExpression'] = []
        for s in sym_exprs:
            if _contains_constant(s):
                continue
            # 构建 BooleanExpression 实例
            be = BooleanExpression.__new__(BooleanExpression)
            be.formula = (str(s)
                          .replace('&', ' AND ')
                          .replace('|', ' OR ')
                          .replace('~', 'NOT ')
                          .replace('^', ' XOR '))
            be.variables = sorted(variables)
            be.operators = operators
            be.sympy_expr = s
            be.truth_table = BooleanExpression._compute_truth_table(be)
            # 过滤常量表达式
            if be.sympy_expr in (BooleanTrue(), BooleanFalse()):
                continue
            # 去重
            key = be.mechanistic_key(** mechanistic_opts)
            if key not in seen_keys:
                seen_keys.add(key)
                results.append(be)
        return results

    # 修复：原代码中该方法为全局函数，改为类内实例方法
    def _check_operators_in_ast(self, allowed_ops: Set[str]) -> bool:
        if self.sympy_expr is None:
            return False
        stack = [self.sympy_expr]
        while stack:
            node = stack.pop()
            # 处理 NOR 模式（Not(Or(...))）
            if isinstance(node, sp.Not) and isinstance(node.args[0], sp.Or):
                if 'NOR' not in allowed_ops:
                    return False
                continue
            # 检查基础运算符
            if isinstance(node, sp.Not) and 'NOT' not in allowed_ops:
                return False
            elif isinstance(node, sp.And) and 'AND' not in allowed_ops:
                return False
            elif isinstance(node, sp.Or) and 'OR' not in allowed_ops:
                return False
            elif isinstance(node, sp.Xor) and 'XOR' not in allowed_ops:
                return False
            elif isinstance(node, sp.Implies) and 'IMPLIES' not in allowed_ops:
                return False
            elif isinstance(node, sp.Equivalent) and 'EQUIV' not in allowed_ops:
                return False
            if hasattr(node, 'args'):
                stack.extend(node.args)
        return True

    # 修复：原代码中该方法为全局函数，改为类内实例方法
    def _get_ast_depth(self) -> int:
        """Calculate the true AST depth of an expression."""
        if self.sympy_expr is None:
            return 0
        # 叶子节点深度为0
        if isinstance(self.sympy_expr, sp.Symbol):
            return 0
        if isinstance(self.sympy_expr, (BooleanTrue, BooleanFalse)):
            return 0
        # 运算符节点深度 = 1 + 子节点最大深度
        if hasattr(self.sympy_expr, 'args') and len(self.sympy_expr.args) > 0:
            child_depths = [self._get_ast_depth_for_node(arg) for arg in self.sympy_expr.args]
            return 1 + max(child_depths)
        return 0

    def _get_ast_depth_for_node(self, node: sp.Expr) -> int:
        """辅助计算AST节点深度"""
        if isinstance(node, sp.Symbol) or isinstance(node, (BooleanTrue, BooleanFalse)):
            return 0
        if isinstance(node, sp.Not) and isinstance(node.args[0], sp.Or):  # NOR 算单层
            return 1
        if hasattr(node, 'args') and len(node.args) > 0:
            child_depths = [self._get_ast_depth_for_node(arg) for arg in node.args]
            return 1 + max(child_depths)
        return 0

    # 修复：原代码中该方法归属错误，改为类内实例方法
    def validate_expression(self, observations: List[BooleanObservation], max_depth: int) -> Tuple[bool, Optional[Dict]]:
        """Validate if expression is consistent with observations and meets constraints."""
        try:
            # 检查表达式是否有效
            if self.sympy_expr is not None:
                # 检查变量合法性
                allowed_symbols = {sp.symbols(v) for v in self.variables}
                free_symbols = self.sympy_expr.free_symbols
                if not free_symbols.issubset(allowed_symbols):
                    return False, None
                # 检查运算符合法性
                if not self._check_operators_in_ast(self.operators):
                    return False, None
                # 禁止布尔常量
                for node in sp.preorder_traversal(self.sympy_expr):
                    if isinstance(node, (BooleanTrue, BooleanFalse)):
                        return False, None
            # 检查AST深度
            if self.sympy_expr is not None:
                ast_depth = self._get_ast_depth()
                if ast_depth > max_depth:
                    return False, None
            # 检查与观察结果一致性
            for obs in observations:
                # 布尔值转0/1（适配evaluate方法输入）
                input_01 = {k: int(v) for k, v in obs.inputs.items()}
                if self.evaluate(input_01) != int(obs.output):
                    return False, None
            return True, self.truth_table
        except:
            return False, None


# -------------------------- 5. 测试用例（完全保留原逻辑，未做任何修改）--------------------------
# 测试用例（修改测试3为逐个验证生成的表达式）
if __name__ == "__main__":
    # 测试1：生成表达式
    test_vars = ['x', 'y']
    test_ops = {'AND', 'OR'}
    test_max_depth = 2
    mechanistic_opts = {
        'apply_commutativity': True,
        'apply_idempotence_and_or': True,
        'flatten_associativity': True
    }

    exprs = BooleanExpression.generate_all_expressions(
        variables=test_vars,
        operators=test_ops,
        max_depth=test_max_depth,
        mechanistic_opts=mechanistic_opts
    )

    obs_strs = ["x=0,y=1->0", "x=1,y=0->0", "x=1,y=1->1"]
    observations = [BooleanObservation.from_string(s) for s in obs_strs]

    valid_exprs = []  # 存储验证通过的表达式
    for i, expr in enumerate(exprs, 1):
        is_valid, truth_table = expr.validate_expression(observations, max_depth=test_max_depth)
        if is_valid:
            valid_exprs.append(expr)

    for expr in valid_exprs:
        clean_formula = re.sub(r'  +', ' ', expr.formula).strip()  
        print(f"Expression: {clean_formula}")