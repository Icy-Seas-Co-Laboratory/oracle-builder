/** In-page confirmation that works in browser and desktop WebViews. */
export function confirmAction(message: string, title = 'Please confirm'): Promise<boolean> {
	return new Promise((resolve) => {
		const previous = document.activeElement instanceof HTMLElement ? document.activeElement : undefined;
		const dialog = document.createElement('dialog');
		dialog.setAttribute('aria-labelledby', 'oracle-confirm-title');
		const heading = document.createElement('h2'); heading.id = 'oracle-confirm-title'; heading.textContent = title;
		const copy = document.createElement('p'); copy.textContent = message;
		const cancel = document.createElement('button'); cancel.type = 'button'; cancel.textContent = 'Cancel';
		const accept = document.createElement('button'); accept.type = 'button'; accept.textContent = 'Confirm';
		const controls = document.createElement('div'); controls.append(cancel, accept); dialog.append(heading, copy, controls);
		const finish = (value: boolean) => { dialog.close(); dialog.remove(); previous?.focus(); resolve(value); };
		cancel.onclick = () => finish(false); accept.onclick = () => finish(true);
		dialog.addEventListener('cancel', (event) => { event.preventDefault(); finish(false); }, { once: true });
		document.body.append(dialog); dialog.showModal(); cancel.focus();
	});
}
