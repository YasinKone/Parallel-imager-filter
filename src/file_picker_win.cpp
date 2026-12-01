
#define NOMINMAX
#include <windows.h>
#include <commdlg.h>

#include <string>
#include <vector>

std::string open_image_file_picker() {
    std::vector<char> file_buffer(32768, '\0');

    OPENFILENAMEA dialog = {};
    dialog.lStructSize = sizeof(dialog);
    dialog.lpstrFile = file_buffer.data();
    dialog.nMaxFile = static_cast<DWORD>(file_buffer.size());

    dialog.lpstrFilter =
        "Image Files (*.png;*.jpg;*.jpeg)\0"
        "*.png;*.jpg;*.jpeg\0"
        "All Files (*.*)\0"
        "*.*\0";

    dialog.nFilterIndex = 1;
    dialog.Flags =
        OFN_FILEMUSTEXIST |
        OFN_PATHMUSTEXIST |
        OFN_NOCHANGEDIR;

    if (GetOpenFileNameA(&dialog)) {
        return std::string(file_buffer.data());
    }

    return "";
}
