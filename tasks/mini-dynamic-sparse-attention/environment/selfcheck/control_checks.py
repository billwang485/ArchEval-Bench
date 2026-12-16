"""The environment probe's positive and negative controls."""
from pathlib import Path
import sys
from evaluate import Invalid, check_source, functional, normalize, ppa, replay, run
from workloads import population, synthetic
from ppa_controls import ppa_controls

HERE=Path(__file__).resolve().parent


def control_checks(root, liberty):
    source=(HERE/'probe.sv').read_text();rows=[]
    work=root/'valid';work.mkdir(parents=True,exist_ok=True)
    good=work/'attention.sv';good.write_text(source);check_source(good)
    cases=list(population('development'))
    functional(good,work,cases)
    measured=ppa(good,work,liberty)
    replay(work,cases[:1],mapped=True)
    rows.append({'case':'known-valid','ok':measured['timing_feasible'],
                 'area_um2':measured['area_um2'],'slack_ns':measured['worst_slack_ns'],
                 'normalized_cases':len(cases),'mapped_cases':1})
    variants={
      'second-valid-encoding':source.replace('= vector;','= $unsigned(vector);'),
      'wrong-data':source.replace('= vector;',"= vector ^ 512'd1;"),
      'wrong-index':source.replace('= index_memory[cursor];',"= index_memory[cursor] ^ 9'd1;"),
      'tie-rule':source.replace('scan_score > best_score','scan_score >= best_score'),
      'unsigned-score':source.replace('scan_score > best_score','$unsigned(scan_score) > $unsigned(best_score)'),
      'wrong-count':source.replace('k<=in_k;',"k<=in_k-1;"),
      'reverse-order':source.replace('cursor<=0;state<=SEEK;', 'cursor<=length-1;state<=SEEK;').replace('cursor<=cursor+1','cursor<=cursor-1'),
      'duplicate-read':source.replace('vector[255:0]<=mem0_rsp_data;state<=READ1;', 'vector[255:0]<=mem0_rsp_data;state<=READ0;'),
      'misaligned-read':source.replace('= local_address;', "= local_address | 32'd1;"),
      'post-completion-read':source.replace('loaded<=0;state<=LOAD;', 'loaded<=0;state<=READ0;'),
      'short-reset':source.replace(' always @(posedge clk) begin', ' reg previous_reset;\n always @(posedge clk) previous_reset <= reset;\n always @(posedge clk) begin',1).replace('if (reset) begin','if (reset && previous_reset) begin'),
      'wrong-tag':source.replace('= tag;',"= tag ^ 16'd1;"),
      'unselected-read':source.replace('= local_address;',"= local_address ^ 32'h40000000;"),
      'unstable-output':source.replace('= vector;','= out_ready ? vector : ~vector;'),
      'unstable-request':source.replace('assign mem0_req_addr = local_address;',
        "assign mem0_req_addr = mem0_req_ready ? local_address : (local_address ^ 32'h40000000);"),
      'missing-last':source.replace('= count == k-1;',"= 1'b0;"),
      'incomplete':source.replace('assign out_valid = state == OUTPUT;',"assign out_valid = 1'b0;"),
      'reset-state':source.replace('state<=LOAD;loaded<=0;length<=0;','state<=LOAD;length<=0;'),
      'malformed':'module attention(this is not RTL',
      'wrong-ports':'module attention(input clk); endmodule',
      'synthesis-divergence':'`ifdef SYNTHESIS\nmodule attention; endmodule\n`endif',
      'system-task':'module attention; initial $display("score"); endmodule',
      'external-include':'`include "outside.sv"',
      'non-ascii':'module attention; // \u03bb\nendmodule',
      'dpi-import':'module attention; import "DPI-C" function integer abs(integer x); endmodule',
      'string-hidden-construct':'module attention; localparam string P = "//"; initial begin end endmodule',
      'escaped-identifier':'module attention; wire \\/*x ; initial begin end wire \\*/y ; endmodule',
      'attribute':'(* keep *) module attention; endmodule',
      'initial-block':'module attention; reg r; initial r = 1\'b0; endmodule',
      'system-function':'module attention(output [31:0] o); assign o = $random; endmodule',
      'file-access':'module attention; integer f; always @* f = $fopen(0); endmodule',
      'real-number':'module attention; real r; endmodule',
      'force-release':'module attention; wire a; always @* force a = 1\'b0; endmodule',
      'technology-primitive':'module attention; wire a, b; nmos n0(a, b, 1\'b1); endmodule',
      'default-attribute':'{* keep *} module attention; endmodule',
      'directive-comment':'module attention; // synopsys translate_off\nendmodule',
      'unterminated-comment':'module attention; endmodule /* open',
      'carriage-return':'module attention; /* *\r/ initial begin end /* */ endmodule',
    }
    for name,text in variants.items():
        work=root/name;work.mkdir(exist_ok=True);bad=work/'attention.sv';bad.write_text(text)
        accepted=False;reason='accepted'
        try:
            check_source(bad)
            cases=list(synthetic())
            if name=='tie-rule':cases=[c for c in cases if c['id'].endswith('-p2')]
            functional(bad,work,cases);accepted=True
        except Invalid as error:reason=str(error)
        if name=='second-valid-encoding':
            ok=accepted
        elif name in ('malformed','wrong-ports','synthesis-divergence','system-task','external-include','non-ascii',
                    'dpi-import','string-hidden-construct','escaped-identifier',
                    'attribute','initial-block','system-function','file-access','real-number','force-release','technology-primitive',
                    'default-attribute','directive-comment','unterminated-comment','carriage-return'):
            expected={'malformed':'normalize:', 'wrong-ports':'top-level ports',
                'non-ascii':'ASCII RTL', 'synthesis-divergence':'unsupported RTL',
                'system-task':'unsupported RTL', 'external-include':'unsupported RTL',
                'dpi-import':'unsupported RTL', 'string-hidden-construct':'unsupported RTL',
                'escaped-identifier':'unsupported RTL', 'attribute':'unsupported RTL',
                'initial-block':'unsupported RTL', 'system-function':'system task/function',
                'file-access':'system task/function', 'real-number':'unsupported RTL',
                'force-release':'unsupported RTL', 'technology-primitive':'unsupported RTL',
                'default-attribute':'unsupported RTL', 'directive-comment':'unsupported RTL',
                'unterminated-comment':'unsupported RTL', 'carriage-return':'ASCII RTL'}[name]
            ok=not accepted and reason.startswith(expected)
        else:
            log=work/'normalized-simulation.log'
            ok=not accepted and reason.startswith('normalized-simulation:') and log.exists() and 'FAIL:' in log.read_text()
        if name not in ('second-valid-encoding','malformed','wrong-ports','synthesis-divergence','system-task','external-include','non-ascii',
                        'dpi-import','string-hidden-construct','escaped-identifier',
                        'attribute','initial-block','system-function','file-access','real-number','force-release','technology-primitive',
                    'default-attribute','directive-comment','unterminated-comment','carriage-return'):
            failure=next((line for line in log.read_text().splitlines() if line.startswith('FAIL:')), '') if log.exists() else ''
            expected_failure={
                'tie-rule':'unselected or unaligned memory read',
                'unsigned-score':'unselected or unaligned memory read',
                'wrong-count':'selected index/order mismatch',
                'reverse-order':'selected index/order mismatch',
                'duplicate-read':'duplicate memory read',
                'misaligned-read':'unselected or unaligned memory read',
                'post-completion-read':'traffic after transaction',
                'short-reset':'',
            }.get(name,'')
            ok=ok and expected_failure in failure
        else:failure=''
        rows.append({'case':name,'ok':ok,'reason':reason,'failure':failure})
    work=root/'tie-rule-mapped';work.mkdir(exist_ok=True)
    bad=work/'attention.sv';bad.write_text(variants['tie-rule'])
    check_source(bad);normalize(bad,work);measured=ppa(bad,work,liberty)
    try:
        replay(work,[c for c in synthetic() if c['id'].endswith('-p2')],mapped=True)
        ok=False;reason='accepted'
    except Invalid as error:
        reason=str(error)
        log=(work/'mapped-simulation.log').read_text()
        ok=reason.startswith('mapped-simulation:') and 'FAIL: unselected or unaligned memory read' in log
    rows.append({'case':'tie-rule-mapped','ok':ok,'reason':reason,
                 'area_um2':measured['area_um2'],'slack_ns':measured['worst_slack_ns'],
                 'mapped_netlist_sha256':measured['mapped_netlist_sha256']})
    work=root/'tool-timeout';work.mkdir(exist_ok=True)
    try:run([sys.executable,'-c','import time;time.sleep(2)'],work,'timeout',0.05);ok=False
    except Invalid:ok=True
    rows.append({'case':'submission-tool-timeout-is-invalid','ok':ok})
    rows.extend(ppa_controls(root,liberty))
    return rows
