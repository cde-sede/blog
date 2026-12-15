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

// The article's sections, as a list of links
const sections = el('ol', 'toc-sections');
const links = headings.map((h, i) => {
	const item = el('li', `toc-${h.tagName.toLowerCase()}`);
	const link = el('a', '', h.textContent.trim());
	link.href = `#${h.id}`;
	link.addEventListener('click', e => {
		e.preventDefault();
		h.scrollIntoView({ behavior: 'smooth', block: 'start' });
		history.replaceState(null, '', `#${h.id}`);
		pin(i);
	});
	item.appendChild(link);
	sections.appendChild(item);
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
	});
	toc.appendChild(list);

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
	current = index;
	const link = links[current];
	if (!link) return;
	link.classList.add('active');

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
