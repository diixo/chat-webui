<script lang="ts">
	import { tick } from 'svelte';
	import {
		Bold,
		Italic,
		Underline,
		Strikethrough,
		Heading1,
		Heading2,
		Heading3,
		List,
		ListOrdered,
		Code,
		Quote,
		Undo2,
		Redo2
	} from '@lucide/svelte';
	import { Button } from '$lib/components/ui/button';
	import { Textarea } from '$lib/components/ui/textarea';

	let { value = $bindable(''), disabled = false }: { value?: string; disabled?: boolean } =
		$props();
	let input = $state<HTMLTextAreaElement | null>(null);
	let undoStack = $state<string[]>([]);
	let redoStack = $state<string[]>([]);
	const maxLength = 50000;
	const formats = [
		{ label: 'Bold', icon: Bold, before: '**', after: '**' },
		{ label: 'Italic', icon: Italic, before: '*', after: '*' },
		{ label: 'Underline', icon: Underline, before: '<u>', after: '</u>' },
		{ label: 'Strikethrough', icon: Strikethrough, before: '~~', after: '~~' },
		{ label: 'Heading 1', icon: Heading1, before: '# ', after: '', block: true },
		{ label: 'Heading 2', icon: Heading2, before: '## ', after: '', block: true },
		{ label: 'Heading 3', icon: Heading3, before: '### ', after: '', block: true },
		{ label: 'Bullet list', icon: List, before: '- ', after: '', block: true },
		{ label: 'Numbered list', icon: ListOrdered, before: '1. ', after: '', block: true },
		{ label: 'Code block', icon: Code, before: '```\n', after: '\n```', block: true },
		{ label: 'Blockquote', icon: Quote, before: '> ', after: '', block: true }
	];

	function updateValue(next: string) {
		if (next === value || next.length > maxLength) return;
		undoStack = [...undoStack.slice(-99), value];
		redoStack = [];
		value = next;
	}

	async function formatText(format: (typeof formats)[number]) {
		if (!input || disabled) return;
		const start = input.selectionStart;
		const end = input.selectionEnd;
		const selected = value.slice(start, end);
		const prefix = format.block && start > 0 && value[start - 1] !== '\n' ? '\n' : '';
		const suffix = format.block && end < value.length && value[end] !== '\n' ? '\n' : '';
		let replacement = format.before + selected + format.after;
		if (format.block && format.label !== 'Code block') {
			replacement = selected
				.split('\n')
				.map(
					(line, index) =>
						(format.label === 'Numbered list' ? `${index + 1}. ` : format.before) + line
				)
				.join('\n');
		}
		const next = value.slice(0, start) + prefix + replacement + suffix + value.slice(end);
		if (next.length > maxLength) return;
		updateValue(next);
		await tick();
		input.focus();
		input.setSelectionRange(
			start + prefix.length + format.before.length,
			start + prefix.length + replacement.length - format.after.length
		);
	}

	async function undo() {
		if (!undoStack.length || disabled) return;
		redoStack = [...redoStack, value];
		value = undoStack[undoStack.length - 1];
		undoStack = undoStack.slice(0, -1);
		await tick();
		input?.focus();
	}

	async function redo() {
		if (!redoStack.length || disabled) return;
		undoStack = [...undoStack, value];
		value = redoStack[redoStack.length - 1];
		redoStack = redoStack.slice(0, -1);
		await tick();
		input?.focus();
	}
</script>

<div class="overflow-hidden rounded-lg border bg-background focus-within:border-ring">
	<div
		class="flex flex-wrap gap-0.5 border-b bg-muted/30 p-2"
		role="group"
		aria-label="Text formatting"
	>
		{#each formats as format (format.label)}
			<Button
				variant="ghost"
				size="icon"
				class="size-7 rounded-sm"
				{disabled}
				aria-label={format.label}
				title={format.label}
				onmousedown={(event) => event.preventDefault()}
				onclick={() => formatText(format)}><format.icon class="size-4" /></Button
			>
		{/each}
		<div class="ml-auto flex gap-0.5">
			<Button
				variant="ghost"
				size="icon"
				class="size-7 rounded-sm"
				aria-label="Undo"
				title="Undo"
				disabled={disabled || !undoStack.length}
				onclick={undo}><Undo2 /></Button
			>
			<Button
				variant="ghost"
				size="icon"
				class="size-7 rounded-sm"
				aria-label="Redo"
				title="Redo"
				disabled={disabled || !redoStack.length}
				onclick={redo}><Redo2 /></Button
			>
		</div>
	</div>
	<Textarea
		id="agent-instructions"
		bind:ref={input}
		{value}
		{disabled}
		maxlength={maxLength}
		aria-label="Instructions"
		placeholder="Describe your agent's role, behavior, and response style."
		class="font-amazon-ember [field-sizing:fixed] h-80 min-h-48 resize-y rounded-none border-0 p-4 text-sm leading-[20px] shadow-none focus-visible:ring-0 dark:bg-transparent"
		oninput={(event) => updateValue(event.currentTarget.value)}
		onkeydown={(event) => {
			if (!(event.ctrlKey || event.metaKey) || event.altKey) return;
			const key = event.key.toLowerCase();
			if (key === 'z' || key === 'y') {
				event.preventDefault();
				if (key === 'y' || event.shiftKey) void redo();
				else void undo();
			} else if (key === 'b' || key === 'i' || key === 'u') {
				event.preventDefault();
				void formatText(formats[key === 'b' ? 0 : key === 'i' ? 1 : 2]);
			}
		}}
	/>
	<div class="flex items-center justify-between gap-3 border-t px-3 py-2">
		<span class="text-xs text-muted-foreground"
			>{value.length.toLocaleString()}/{maxLength.toLocaleString()}</span
		>
		<Button variant="ghost" size="sm" disabled>Refine</Button>
	</div>
</div>
