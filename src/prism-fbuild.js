// Prism grammar for funcbuild (.fb build scripts).
// Follows the lexer described in funcbuild's SYNTAX.md:
// '#' comments, '...'/"..." strings and `...` commands with { expr }
// interpolation, [ ... ] path literals, when/where/and/or/not keywords.
import Prism from 'prismjs';
import 'prismjs/components/prism-bash.js';

const interpolation = {
	pattern: /\{[^{}]*\}/,
	inside: {
		'interpolation-punctuation': { pattern: /^\{|\}$/, alias: 'punctuation' },
		expression: { pattern: /[\s\S]+/, inside: null }, // filled in below: fbuild itself
	},
};

const name = String.raw`(?:@\w*|\b[A-Za-z_]\w*)`;
// One parameter of a parenthesized list, with an optional annotation: x, @rest, x: Int|"a"
const param = String.raw`[ \t]*${name}(?:[ \t]*:[ \t]*[^,()\n]+?)?[ \t]*`;
const paramList = String.raw`\((?:${param},)*${param}\)`;
const paramsInside = {
	'class-name': /\b[A-Z]\w*/,
	string: /(["'])(?:\\.|(?!\1)[^\\])*\1/,
	number: /-?\b\d+(?:\.\d+)?\b/,
	parameter: { pattern: new RegExp(name), alias: 'variable' },
	operator: /\|/,
	punctuation: /[(),:<>]/,
};

const fbuild = {
	// Comments go first; the greedy strings below win back a '#' inside them.
	comment: { pattern: /#.*/, greedy: true },
	// A field of a command's value: `cmd`.status(). Its backtick is left as text,
	// so the greedy command below still takes the whole command.
	'command-field': {
		pattern: /(`)(?:\.(?:[A-Za-z_]\w*|\d+))+/,
		lookbehind: true,
		alias: 'property',
	},
	string: {
		pattern: /(["'])(?:\\[\s\S]|(?!\1)[^\\\n])*\1/,
		greedy: true,
		inside: { escape: /\\[\s\S]/, interpolation },
	},
	command: {
		pattern: /`(?:\\[\s\S]|[^\\`])*`/,
		greedy: true,
		alias: 'string',
		inside: {
			interpolation,
			// -c, -O2, --release, --prefix=/usr
			flag: { pattern: /(^`|\s)--?[A-Za-z][\w-]*(?:=[^\s`{]*)?/, lookbehind: true },
		},
	},
	path: {
		pattern: /\[[^\[\]\n]*\]/,
		greedy: true,
		alias: 'string',
		inside: { punctuation: /^\[|\]$/, glob: /\*\*?|\?/ },
	},
	// type Point(x: Int, y) = ...: before 'declaration' takes the word type
	'constructor-parameters': {
		pattern: new RegExp(String.raw`((?:^|\n)[ \t]*type[ \t]+[A-Za-z_]\w*)${paramList}`),
		lookbehind: true,
		greedy: true,
		inside: paramsInside,
	},
	// `type NAME(...)` and `method NAME.MNAME`: contextual keywords at line start.
	declaration: {
		pattern: /(^[ \t]*)(?:type|method)(?=[ \t]+[A-Za-z_])/m,
		lookbehind: true,
		alias: 'keyword',
	},
	// Top-level definitions: NAME = ... and NAME ~= ...
	definition: {
		pattern: /(^[ \t]*)[A-Za-z_]\w*(?=[ \t]*~?=(?!=))/m,
		lookbehind: true,
	},
	// Lambda and constructor parameters
	parameters: [
		// (a, b: Int) ->
		{ pattern: new RegExp(String.raw`${paramList}(?=[ \t]*->)`), greedy: true, inside: paramsInside },
		// f = a, b -> ...    and the grouping form (a, b, @rest -> ...), not a call's arguments
		{
			pattern: new RegExp(String.raw`((?:=|(?:^|[^\w)\]>])\()[ \t]*)(?:${name}[ \t]*,[ \t]*)+${name}(?=[ \t]*->)`, 'm'),
			lookbehind: true,
			inside: paramsInside,
		},
	],
	// x -> ..., @deps -> ...
	parameter: { pattern: new RegExp(String.raw`${name}(?=[ \t]*->)`), alias: 'variable' },
	// where o = ..., n = ...
	binding: {
		pattern: /((?:\bwhere|,)[ \t]+)[A-Za-z_]\w*(?=[ \t]*=(?!=))/,
		lookbehind: true,
		alias: 'variable',
	},
	keyword: /\b(?:when|where|else|and|or|not|match)\b/,
	boolean: { pattern: /\b(?:true|false|nil)\b/, alias: 'constant' },
	// Field access after a name or a closing bracket: opts.release, Point.add, t.0.
	// Before class-name and number, which would otherwise take Point and the 0;
	// the name must start with a letter so 1.5 stays a number.
	field: {
		pattern: /(\b[A-Za-z_]\w*|[)\]}])(?:\.(?:[A-Za-z_]\w*|\d+))+/,
		lookbehind: true,
		alias: 'property',
	},
	// Implicit-argument projections (.o, .0) and captures (@, @deps)
	projection: {
		pattern: /(^|[^\w)\]}.])\.(?:[A-Za-z_]\w*|\d+)/,
		lookbehind: true,
		alias: 'variable',
	},
	capture: { pattern: /@\w*/, alias: 'variable' },
	number: /\b\d+(?:\.\d+)?\b/,
	// Classes and generic constructors: Point, Tuple<...>, Parser<...>, Int
	'class-name': /\b[A-Z][a-z]\w*\b/,
	// Upper-case names, by convention the script's settings: CXX, CXXFLAGS, _GLOBALS
	global: /\b_*[A-Z][A-Z0-9_]*\b/,
	function: /\b[A-Za-z_]\w*(?=\s*\()/,
	// Map keys and annotated params: { short: ..., help: ... }, (x: Int)
	property: /\b[A-Za-z_]\w*(?=[ \t]*:(?!:))/,
	arrow: { pattern: /->|\|>|>>|<-/, alias: 'operator' },
	spread: { pattern: /\.\.\./, alias: 'operator' },
	operator: /\|\||~=|\/\/|==|!=|<=|>=|[=<>+\-*\/%&~|]/,
	punctuation: /[{}()\[\],.:;]/,
};

interpolation.inside.expression.inside = fbuild;

Prism.languages.fbuild = fbuild;
Prism.languages.fb = fbuild;

// fsh, the shell that mixes POSIX lines with funcbuild. A line is funcbuild when
// it starts with '@' or defines a name (NAME = ...); otherwise it is shell, up to
// a '|>' after which it is funcbuild, until 'sh.|' (sh.&&, sh.>, ...) hands the
// rest back to the shell. Backtick bodies are shell lines with { expr } inside.
// A regex grammar can't follow those switches, so lines are split here and each
// piece is highlighted with the grammar it belongs to.
// Bash's rules for a command's body, minus its own `...` substitution, which would
// take the whole command before the { expr } interpolation is seen.
const bash = Prism.languages.bash;
const shellBody = {
	'command-delimiter': { pattern: /^`|`$/, alias: 'punctuation' },
	interpolation,
	...bash,
	variable: bash.variable.filter(rule => !String(rule.pattern || rule).includes('`')),
};
const fshFbuild = { ...fbuild, command: { ...fbuild.command, inside: shellBody } };

const encode = s => s.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
const token = (type, text) => `<span class="token ${type}">${encode(text)}</span>`;
const highlight = (text, grammar) => text ? Prism.highlight(text, grammar, 'fsh') : '';
const handoffRe = /^sh\.(?:\|\||&&|>>|[|&>;<])/;

// Positions, outside quotes, of the trailing comment, the first '|>' and the
// first shell hand-off after it.
const scanFsh = line => {
	let quote = null, pipe = -1, handoff = -1, handoffLen = 0;
	for (let i = 0; i < line.length; i++) {
		const c = line[i];
		if (quote) {
			if (c === '\\' && quote !== "'") i++;
			else if (c === quote) quote = null;
		} else if (c === '"' || c === "'" || c === '`') quote = c;
		else if (c === '#' && (i === 0 || /\s/.test(line[i - 1]))) return { comment: i, pipe, handoff, handoffLen };
		else if (pipe < 0 && line.startsWith('|>', i)) { pipe = i; i++; }
		else if (pipe >= 0 && handoff < 0 && !/\w/.test(line[i - 1] || '')) {
			const m = handoffRe.exec(line.slice(i));
			if (m) { handoff = i; handoffLen = m[0].length; i += handoffLen - 1; }
		}
	}
	return { comment: -1, pipe, handoff, handoffLen };
};

const highlightFshLine = line => {
	const { comment, pipe, handoff, handoffLen } = scanFsh(line);
	const body = comment >= 0 ? line.slice(0, comment) : line;
	const tail = comment >= 0 ? token('comment', line.slice(comment)) : '';

	const prompt = /^([ \t]*)@/.exec(body);
	if (prompt)
		return encode(prompt[1]) + token('prompt', '@') + highlight(body.slice(prompt[0].length), fshFbuild) + tail;
	if (/^[ \t]*[A-Za-z_]\w*[ \t]*~?=(?!=)/.test(body))
		return highlight(body, fshFbuild) + tail;
	if (pipe < 0)
		return highlight(body, bash) + tail;

	const shell = highlight(body.slice(0, pipe), bash) + token('arrow operator', '|>');
	if (handoff < 0)
		return shell + highlight(body.slice(pipe + 2), fshFbuild) + tail;
	return shell + highlight(body.slice(pipe + 2, handoff), fshFbuild)
		+ token('handoff keyword', body.slice(handoff, handoff + handoffLen))
		+ highlight(body.slice(handoff + handoffLen), bash) + tail;
};

export const highlightFsh = code => code.split('\n').map(highlightFshLine).join('\n');
