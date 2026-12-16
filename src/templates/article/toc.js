// Article navigation, built from the page itself:
// - a sidebar ("sommaire") with the h2/h3 of the article's first markdown block,
//   highlighting the section being read and scrolling to one on click;
// - on a page that is part of a series (a <section class="series"> holding the
//   series' list of parts), the sidebar lists every part with the current one's
//   sections under it, and previous/next links are added to the article.
const main = document.querySelector('main');
const article = main?.querySelector(':scope > .markdown');
if (!article)
	return ;

const headings = [...article.querySelectorAll('h2[id], h3[id]')];

// Series: its title, its parts, and which one this page is.
const series = main.querySelector('section.series');
const pageName = url => new URL(url, location.href).pathname.replace(/\.html$/, '').replace(/\/index$/, '/');
const parts = series ? [...series.querySelectorAll('ol > li > a')].map(a => ({ href: a.getAttribute('href'), title: a.textContent.trim() })) : [];
const currentPart = parts.findIndex(p => pageName(p.href) === pageName(location.href));
const inSeries = currentPart >= 0;

if (!inSeries && headings.length < 3)
	return ;

const el = (tag, className, text) => {
	const node = document.createElement(tag);
	if (className) node.className = className;
	if (text !== undefined) node.textContent = text;
	return node;
};

// An <aside>, not a <nav>: navbar.css styles every nav element.
const toc = el('aside', 'toc');
toc.setAttribute('role', 'navigation');

// A folded list under an item of the sidebar (.has-sub gets the item its
// chevron); toc.css unfolds it when the item is .open (it holds the current
// section), .hovered (see "Unfolding on hover" below) or has the focus.
const foldedList = (item, className) => {
	const wrap = el('div', 'toc-sub');
	const list = el('ol', className);
	wrap.appendChild(list);
	item.appendChild(wrap);
	item.classList.add('has-sub');
	return list;
};

// The article's sections, as a list of links, each h2's h3s folded under it.
const sections = el('ol', 'toc-sections');
let group = null;	// the h2 item that the next h3s belong to
const groups = [];	// for each heading, the h2 item that holds it
const links = headings.map((h, i) => {
	const item = el('li', `toc-${h.tagName.toLowerCase()}`);
	if (h.tagName === 'H2')
		group = item;
	if (h.tagName === 'H2' || !group)
		sections.appendChild(item);
	else
		(group.querySelector(':scope > .toc-sub > ol') || foldedList(group)).appendChild(item);
	groups.push(group);
	const link = el('a', '', h.textContent.trim());
	link.href = `#${h.id}`;
	link.addEventListener('click', e => {
		e.preventDefault();
		h.scrollIntoView({ behavior: 'smooth', block: 'start' });
		history.replaceState(null, '', `#${h.id}`);
		pin(i);
	});
	item.prepend(link);
	return link;
});

if (inSeries) {
	const seriesTitle = series.querySelector('h2')?.textContent.trim() || 'Series';
	toc.setAttribute('aria-label', seriesTitle);
	toc.appendChild(el('div', 'toc-title', seriesTitle));

	const list = el('ol', 'toc-parts');
	parts.forEach((part, i) => {
		const item = el('li', i === currentPart ? 'toc-part current' : 'toc-part');
		const link = el('a', '');
		link.href = i === currentPart ? '#' : part.href;
		link.append(el('span', 'toc-part-number', `${i + 1}`), el('span', 'toc-part-title', part.title));
		if (i === currentPart) {
			link.setAttribute('aria-current', 'page');
			link.addEventListener('click', e => {
				e.preventDefault();
				window.scrollTo({ top: 0, behavior: 'smooth' });
				history.replaceState(null, '', location.pathname);
			});
		}
		item.appendChild(link);
		if (i === currentPart && headings.length)
			item.appendChild(sections);
		list.appendChild(item);
		part.item = item;
	});
	toc.appendChild(list);

	// The other parts' sections (their h2s), read from their pages once the
	// browser is idle, folded under each part. A part whose page can't be read
	// (a file:// URL, a network error) just stays without them.
	const loadSections = async part => {
		const response = await fetch(part.href);
		if (!response.ok) return;
		const page = new DOMParser().parseFromString(await response.text(), 'text/html');
		const found = [...(page.querySelector('main > .markdown')?.querySelectorAll('h2[id]') ?? [])];
		if (!found.length) return;
		const list = foldedList(part.item, 'toc-sections');
		for (const h of found) {
			const item = el('li', 'toc-h2');
			const link = el('a', '', h.textContent.trim());
			link.href = `${part.href}#${h.id}`;
			item.appendChild(link);
			list.appendChild(item);
		}
	};
	const others = parts.filter((_, i) => i !== currentPart);
	(window.requestIdleCallback || (f => setTimeout(f, 500)))(() =>
		others.forEach(part => loadSections(part).catch(() => {})));

	// Previous / next, at the end of the article and (on narrow screens, where
	// the sidebar is hidden) at its top.
	const prev = parts[currentPart - 1], next = parts[currentPart + 1];
	const card = (part, index, rel) => {
		const link = el('a', `series-pager-${rel}`);
		link.href = part.href;
		link.rel = rel;
		link.append(
			el('span', 'series-pager-label', rel === 'prev' ? `← Read previous · Part ${index + 1}` : `Read next · Part ${index + 1} →`),
			el('span', 'series-pager-title', part.title));
		return link;
	};
	const pager = el('div', 'series-pager');
	if (prev) pager.appendChild(card(prev, currentPart - 1, 'prev'));
	if (next) pager.appendChild(card(next, currentPart + 1, 'next'));
	article.appendChild(pager);
	// The list of parts at the end is replaced by the sidebar and these links
	// (it stays in the page, as their source and for readers without scripts).
	document.body.classList.add('has-series-nav');

	const top = el('div', 'series-top');
	top.appendChild(el('span', 'series-top-position', `Part ${currentPart + 1} of ${parts.length}`));
	for (const [part, label] of [[prev, '← Previous'], [next, 'Next →']]) {
		if (!part) continue;
		const link = el('a', '', label);
		link.href = part.href;
		link.title = part.title;
		top.appendChild(link);
	}
	article.prepend(top);
} else {
	toc.setAttribute('aria-label', 'Contents');
	toc.appendChild(el('div', 'toc-title', 'Contents'));
	toc.appendChild(sections);
}

// Unfolding on hover. Once the pointer has rested on a line for a moment (so
// a sweep across the list doesn't act on everything it crosses), the hovered
// items below that line fold, and the line unfolds if it has a folded list.
// Items above the pointer never fold: that would pull the list up under it,
// onto another line, which would unfold in turn. Everything hovered folds when
// the pointer leaves the sidebar.
const HOVER_DELAY = 150, LEAVE_DELAY = 300;
let hoverTimer = 0, leaveTimer = 0;
const rest = line => {
	for (const other of toc.querySelectorAll('.hovered'))
		if (!other.contains(line) && line.compareDocumentPosition(other) & Node.DOCUMENT_POSITION_FOLLOWING)
			other.classList.remove('hovered');
	line.closest('.has-sub')?.classList.add('hovered');
};
toc.addEventListener('pointerover', e => {
	clearTimeout(hoverTimer);
	const line = e.target.closest('li');
	if (line)
		hoverTimer = setTimeout(() => rest(line), HOVER_DELAY);
});
toc.addEventListener('pointerenter', () => clearTimeout(leaveTimer));
toc.addEventListener('pointerleave', () => {
	clearTimeout(hoverTimer);
	leaveTimer = setTimeout(() => {
		for (const item of toc.querySelectorAll('.hovered'))
			item.classList.remove('hovered');
	}, LEAVE_DELAY);
});

// Two-column layout: the sidebar, then everything that was already in <main>.
const body = el('div', 'article-body');
body.append(...main.childNodes);
main.append(toc, body);
document.body.classList.add('has-toc');

// The current section is the last heading that has scrolled past the top
// third of the viewport; at the very bottom of the page it is the last one.
// A clicked entry stays active until the smooth scroll it started is over,
// even when its section is too short to reach the top third on its own.
let current = -1;
let pinned = null, clicks = 0;
const pin = index => {
	const click = ++clicks;
	pinned = index;
	setActive(index);
	const release = () => { if (click === clicks) pinned = null; };
	window.addEventListener('scrollend', release, { once: true });
	setTimeout(release, 1500);
};

const update = () => {
	if (pinned !== null || !headings.length) return;
	const line = window.innerHeight / 3;
	let index = -1;
	for (let i = 0; i < headings.length; i++) {
		if (headings[i].getBoundingClientRect().top > line) break;
		index = i;
	}
	if (window.innerHeight + window.scrollY >= document.documentElement.scrollHeight - 2)
		index = headings.length - 1;
	setActive(index);
};

function setActive(index) {
	if (index === current) return;

	links[current]?.classList.remove('active');
	groups[current]?.classList.remove('open');
	current = index;
	const link = links[current];
	if (!link) return;
	link.classList.add('active');
	groups[current]?.classList.add('open');

	// Keep the active entry visible when the sidebar itself scrolls.
	const top = link.offsetTop - toc.clientHeight / 2;
	if (link.offsetTop < toc.scrollTop || link.offsetTop + link.offsetHeight > toc.scrollTop + toc.clientHeight)
		toc.scrollTo({ top, behavior: 'smooth' });
}

// On a series page, open the sidebar scrolled to the current part.
if (inSeries) {
	const part = toc.querySelector('.toc-part.current');
	toc.scrollTop = Math.max(0, part.offsetTop - 80);
}

let pending = false;
const schedule = () => {
	if (pending) return;
	pending = true;
	requestAnimationFrame(() => { pending = false; update(); });
};
window.addEventListener('scroll', schedule, { passive: true });
window.addEventListener('resize', schedule);
update();
