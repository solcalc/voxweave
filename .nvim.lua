-- leader-R to run ./venv/bin/python gui.py
vim.api.nvim_set_keymap('n', '<leader>R', ':!./.venv/bin/python gui.py<CR>', { noremap = true, silent = true })
