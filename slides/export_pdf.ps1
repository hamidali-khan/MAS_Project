# Export the PPTX deck to PDF with PowerPoint (Windows).
# Usage: powershell -ExecutionPolicy Bypass -File slides/export_pdf.ps1
$here = Split-Path -Parent $MyInvocation.MyCommand.Path
$pptx = Join-Path $here "Final_Slides_Group08.pptx"
$pdf = Join-Path $here "Final_Slides_Group08.pdf"
$app = New-Object -ComObject PowerPoint.Application
try {
    $pres = $app.Presentations.Open($pptx, $true, $false, $false)
    $pres.SaveAs($pdf, 32)
    $pres.Close()
} finally {
    $app.Quit()
    [System.Runtime.InteropServices.Marshal]::ReleaseComObject($app) | Out-Null
}
Write-Output "saved $pdf"
