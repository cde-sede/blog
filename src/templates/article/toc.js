// Table of contents ("sommaire") for articles: built from the h2/h3 of the
// article's first markdown block, highlights the section being read, and
// scrolls to a section on click.
const main = document.querySelector('main');
const article = main?.querySelector(':scope > .markdown');
if (!article)
	return ;

const headings = [...article.querySelectorAll('h2[id], h3[id]')];
if (headings.length < 3)
	return ;

// An <aside>, not a <nav>: navbar.css styles every nav element.
const toc = document.createElement('aside');
toc.className = 'toc';
toc.setAttribute('role', 'navigation');
toc.setAttribute('aria-label', 'Contents');

const title = document.createElement('div');
title.className = 'toc-title';
title.textContent = 'Contents';
toc.appendChild(title);

const list = document.createElement('ol');
const links = headings.map((h, i) => {
	const item = document.createElement('li');
	item.className = `toc-${h.tagName.toLowerCase()}`;
	const link = document.createElement('a');
	link.href = `#${h.id}`;
	link.textContent = h.textContent.trim();
	link.addEventListener('click', e => {
		e.preventDefault();
		h.scrollIntoView({ behavior: 'smooth', block: 'start' });
		history.replaceState(null, '', `#${h.id}`);
		pin(i);
	});
	item.appendChild(link);
	list.appendChild(item);
	return link;
});
toc.appendChild(list);

// Two-column layout: the sidebar, then everything that was already in <main>.
const body = document.createElement('div');
body.className = 'article-body';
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
	if (pinned !== null) return;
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

let pending = false;
const schedule = () => {
	if (pending) return;
	pending = true;
	requestAnimationFrame(() => { pending = false; update(); });
};
window.addEventListener('scroll', schedule, { passive: true });
window.addEventListener('resize', schedule);
update();
